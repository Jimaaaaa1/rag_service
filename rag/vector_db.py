import torch
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from rag.config import DB_FAISS_PATH, EMBEDDING_DEVICE, EMBEDDING_MULTI_PROCESS, MODEL_NAME


def resolve_torch_device(value: str = "auto") -> str:
    requested = str(value or "auto").strip().lower()
    if requested and requested != "auto":
        return requested
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def load_vector_db() -> FAISS:
    """Load the FAISS vector database with embeddings"""
    try:
        device = resolve_torch_device(EMBEDDING_DEVICE)
        # 初始化嵌入模型
        embeddings = HuggingFaceEmbeddings(
            model_name=MODEL_NAME,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
            multi_process=EMBEDDING_MULTI_PROCESS,
        )

        # 使用新的加载方式（注意：load_local 已改为更安全的方式）
        db = FAISS.load_local(
            folder_path=DB_FAISS_PATH,
            embeddings=embeddings,
            allow_dangerous_deserialization=True,  # 允许 pickle 反序列化（必须）
            index_name="index",  # 默认为 "index"，如果你保存时用了其他名字要对应
        )
        return db
    except Exception as e:
        raise RuntimeError(f"知识库加载失败: {str(e)}")
