import sys
sys.dont_write_bytecode = True

from typing import List
from pydantic import BaseModel, Field

from langchain.agents.output_parsers import OpenAIFunctionsAgentOutputParser
from langchain.agents import tool
from langchain.prompts import ChatPromptTemplate
from langchain.schema.agent import AgentFinish
from langchain.tools.render import format_tool_to_openai_function


RAG_K_THRESHOLD = 5


class ApplicantID(BaseModel):
  """
  List of IDs of the applicants to retrieve resumes for
  """
  id_list: List[str] = Field(..., description="List of IDs of the applicants to retrieve resumes for")

class JobDescription(BaseModel):
  """
  Descriptions of a job to retrieve similar resumes for
  """
  job_description: str = Field(..., description="Descriptions of a job to retrieve similar resumes for") 



class RAGRetriever():
  def __init__(self, vectorstore_db, df):
    self.vectorstore = vectorstore_db
    self.df = df

  def __reciprocal_rank_fusion__(self, document_rank_list: list[dict], k=50):
    fused_scores = {}
    for doc_list in document_rank_list:
      for rank, (doc, _) in enumerate(doc_list.items()):
        if doc not in fused_scores:
          fused_scores[doc] = 0
        fused_scores[doc] += 1 / (rank + k)
    reranked_results = {doc: score for doc, score in sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)}
    return reranked_results

  def __retrieve_docs_id__(self, question: str, k=50):
    docs_score = self.vectorstore.similarity_search_with_score(question, k=k)
    docs_score = {str(doc.metadata["ID"]): score for doc, score in docs_score}
    return docs_score

  def retrieve_id_and_rerank(self, subquestion_list: list):
    document_rank_list = []
    for subquestion in subquestion_list:
      document_rank_list.append(self.__retrieve_docs_id__(subquestion, RAG_K_THRESHOLD))
    reranked_documents = self.__reciprocal_rank_fusion__(document_rank_list)
    return reranked_documents

  def retrieve_documents_with_id(self, doc_id_with_score: dict, threshold=3):
    id_resume_dict = dict(zip(self.df["ID"].astype(str), self.df["Resume"]))
    retrieved_ids = list(sorted(doc_id_with_score, key=doc_id_with_score.get, reverse=True))[:threshold]
    retrieved_documents = []
    
    for id in retrieved_ids:
        resume_text = str(id_resume_dict.get(id, ""))
        # Truncate to fix free-tier TPM limits
        truncated = resume_text[:1500] + "\n\n[... Resume truncated due to rate limits ...]" if len(resume_text) > 1500 else resume_text
        retrieved_documents.append("Applicant ID " + id + "\n" + truncated)
    return retrieved_documents
   


class SelfQueryRetriever(RAGRetriever):
  def __init__(self, vectorstore_db, df):
    super().__init__(vectorstore_db, df)

    self.prompt = ChatPromptTemplate.from_messages([
      ("system", "You are an expert in talent acquisition. You MUST use and call the provided tools (like retrieve_applicant_id or retrieve_applicant_jd) to fetch information to answer the user request."),
      ("user", "{input}")
    ])
    self.meta_data = {
      "rag_mode": "",
      "query_type": "no_retrieve",
      "extracted_input": "",
      "subquestion_list": [],
      "retrieved_docs_with_scores": []
    }

  def retrieve_docs(self, question: str, llm, rag_mode: str):
    @tool(args_schema=ApplicantID)
    def retrieve_applicant_id(id_list: list):
      """Retrieve resumes for applicants in the id_list"""
      retrieved_resumes = []

      for id in id_list:
        try:
          resume_df = self.df[self.df["ID"].astype(str) == id].iloc[0][["ID", "Resume"]]
          resume_text = str(resume_df["Resume"])
          # Truncate to avoid exceeding free-tier TPM limits
          truncated_resume = resume_text[:2000] + "\n\n[... Resume truncated for speed ...]" if len(resume_text) > 2000 else resume_text
          resume_with_id = "Applicant ID " + resume_df["ID"].astype(str) + "\n" + truncated_resume
          retrieved_resumes.append(resume_with_id)
        except:
          return []
      return retrieved_resumes

    @tool(args_schema=JobDescription)
    def retrieve_applicant_jd(job_description: str):
      """Retrieve similar resumes given a job description"""
      subquestion_list = [job_description]

      if rag_mode == "RAG Fusion":
        subquestion_list += llm.generate_subquestions(question)
        
      self.meta_data["subquestion_list"] = subquestion_list
      retrieved_ids = self.retrieve_id_and_rerank(subquestion_list)
      self.meta_data["retrieved_docs_with_scores"] = retrieved_ids
      retrieved_resumes = self.retrieve_documents_with_id(retrieved_ids)
      return retrieved_resumes
    
    def router(response):
      if hasattr(response, "tool_calls") and response.tool_calls:
        tool_call = response.tool_calls[0]
        tool_name = tool_call["name"]
        tool_input = tool_call["args"]
        
        toolbox = {
          "retrieve_applicant_id": retrieve_applicant_id,
          "retrieve_applicant_jd": retrieve_applicant_jd
        }
        
        self.meta_data["query_type"] = tool_name
        self.meta_data["extracted_input"] = tool_input
        return toolbox[tool_name].run(tool_input)
      else:
        # Fallback to retrieve_applicant_jd as a default if no tool or output is structured
        self.meta_data["query_type"] = "retrieve_applicant_jd"
        self.meta_data["extracted_input"] = {"job_description": question}
        return retrieve_applicant_jd.run({"job_description": question})
      
    self.meta_data["rag_mode"] = rag_mode
    llm_func_call = llm.llm.bind_tools([retrieve_applicant_id, retrieve_applicant_jd])

    # Direct pipe to router without OpenAIFunctionsAgentOutputParser
    chain = self.prompt | llm_func_call | router
    result = chain.invoke({"input": question})

    return result
