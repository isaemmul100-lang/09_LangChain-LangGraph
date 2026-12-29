"""
문서 분활, 임베딩, 벡터스토어를 만드는 로직을 작성해놓는 모듈
"""
import json
from pathlib import Path
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_text_splitters import MarkdownHeaderTextSplitter

load_dotenv()

# 현재 작성하는 파일(ohgi_data.py)의 파일 위치 - 프로젝트 루트
REPO = Path(__file__).resolve().parent.parent

# 규정집 데이터가 위치한 경로
DATA = REPO / "data"

# Chroma 벡터 데이터베이스 파일이 영구 저장될 경로
CHROMA_DIR = REPO / "chroma_db"

# 임베딩 및 유사도검색에 쓰일 임베딩 모델
EMBEDDING_MODEL = "text-embedding-3-large"


# 메뉴 목록 읽어오는 함수
def load_menus() -> list[dict]:
    with open(DATA/"menus.json", encoding="utf-8") as f:
        return json.load(f)

# Document Loader & Splitter 함수
def load_articles() -> list[Document]:
    # 1. ## 장제목(chapter)과 ### 조제목(article)을 기준으로 텍스트를 분활하는 분할기 생성
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("##", "chapter"),
            ("###", "article")
        ]
    )
    
    # 2. 1에서 만든 분할기를 이용 마크다운 규정집을 읽어서 분할된 Document 목록 생성
    sections = Path(DATA/"ohgi_regulations.md").read_text(encoding="utf-8")
    sections = header_splitter.split_text(sections)
    # 3. 머릿말(첫 페이지 제목)을 제외하고 35개 조문의 Document List 구성
    # -> 임베딩할 때 조문 제목이 함께 반영되도록 page_content 앞에 조문 제목을 붙이기
    # 메타데이터 
    # source : "ohgi_regulations.md", 
    # chapter : 예시 -> 제3장 취소와 환불
    # article : 예시 -> 제13조 (환불 처리 기간)
    # article_no : 예시 -> 제13조
    splited_documents = [
        Document(
            page_content=f"{s.metadata['article']}\n{s.page_content}",
            metadata={
                "source": "ohgi_regulations.md",
                "chapter": s.metadata["chapter"],
                "article": s.metadata["article"],
                "article_no": s.metadata["article"].split(" ")[0]
                }
        )
        for s in sections
        if "article" in s.metadata
    ]
    return splited_documents

# VectorStore 반환하는 함수
def get_vectorstore() -> Chroma:
    vectorstore = Chroma(
        collection_name="ohgi_regulations",
        embedding_function=OpenAIEmbeddings(model=EMBEDDING_MODEL),
        persist_directory=str(CHROMA_DIR)
    )

    # 임베딩해서 문서 넣을 때 문서 ID를 기준으로 저장된 데이터가 있으면 저장하지 않게
    if not vectorstore.get(limit=1)["ids"]:
        # articles 읽어오기
        articles = load_articles()

        # article_no를 고유한 id값으로 해서 articles를 임베딩하고 영구 저장한다.
        vectorstore.add_documents(articles, ids=[a.metadata["article_no"] for a in articles])

    # 벡터스토어 생성
    return vectorstore
