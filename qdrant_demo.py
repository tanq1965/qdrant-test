from dotenv import load_dotenv
import os
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
load_dotenv()
URL_ENDPOINT = os.getenv("QDRANT_URL")
key = os.getenv("QDRANT_API_KEY")
client = QdrantClient(
    url = URL_ENDPOINT,
    api_key = key
)

client.create_collection(
    "sample_100_points",
    vectors_config = VectorParams(size = 384, distance = Distance.DOT)
)

print("Collection Created.")

# success = client.upsert(
#     "test_collection1",
#     wait = True,
#     points = [PointStruct(id =  1, vector = [i for i in range(150)], payload = {"name" : "vector1", "class": "hello1"}),
#               PointStruct(id =  2, vector = [i**2 for i in range(150)], payload = {"name" : "vector2", "class": "hello2"}),
#               PointStruct(id =  3, vector = [i**3 for i in range(150)], payload = {"name" : "vector3", "class": "hello3"})]
# )

# print(success)