import hashlib
from subgraph_extraction.datasets import deserialize

def roots(blob):
 nodes,r,_,_=deserialize(blob).values();return int(nodes[0]),int(nodes[1]),int(r)

def records(env,db):
 with env.begin(db=db) as tx:return {int(k):bytes(v) for k,v in tx.cursor() if len(k)==8 and k.isdigit()}

def dbhash(env,db):
 h=hashlib.sha256()
 with env.begin(db=db) as tx:
  for k,v in tx.cursor():h.update(k);h.update(v)
 return h.hexdigest()
