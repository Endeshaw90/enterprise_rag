from vectorstore import load_vectorstore
from sparse_search import BM25SearchEngine
from hybrid_retriever import hybrid_retrieve
from rag_pipeline import execute_rag, is_conversational_greeting

vs = load_vectorstore()
bm25 = BM25SearchEngine()

print('--- TEST 1: Greeting ---')
g_res = execute_rag('Hi', [], mode='direct_source')
print(g_res['answer'])

print('\n--- TEST 2: AI Engineering Question ---')
docs = hybrid_retrieve('What are the key concepts in AI Engineering?', vs, bm25, top_k=3)
res = execute_rag('What are the key concepts in AI Engineering?', docs, mode='direct_source')
print(res['answer'])
