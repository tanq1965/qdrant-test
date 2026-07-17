from sentence_transformers import SentenceTransformer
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

sentences = [
    "A major tech company unveiled its latest quantum computer prototype.",
    "Global markets experienced high volatility amid changing trade policies.",
    "Researchers have developed a new vaccine targeting resistant viral strains.",
    "The upcoming lunar eclipse will be visible across North America.",
    "A local bakery won the national award for best artisanal bread.",
    "Several airlines canceled flights due to severe winter weather warnings.",
    "The central bank announced a slight increase in interest rates.",
    "A new artificial intelligence tool can generate realistic 3D models.",
    "Citizens gathered downtown to protest the proposed tax hikes.",
    "The marine biology team tagged fifty great white sharks this season.",
    "A popular streaming service is raising its monthly subscription fee.",
    "The historic downtown theater is undergoing a massive renovation.",
    "Renewable energy accounted for over half of the grid's power today.",
    "A major data breach exposed the personal information of millions.",
    "The tennis champion secured her fifth consecutive grand slam title.",
    "Local farmers are reporting a record harvest this autumn.",
    "A revolutionary solid-state battery promises to double EV range.",
    "The newly elected mayor promised to improve public transportation.",
    "Astronomers captured the clearest image yet of a distant black hole.",
    "A fast-growing startup reached a billion-dollar valuation in record time.",
    "Healthcare workers are demanding better protective gear and fair wages.",
    "The documentary film won prestigious awards at three international festivals.",
    "Authorities warned residents about a spike in neighborhood burglaries.",
    "A newly discovered dinosaur fossil challenges previous evolutionary theories.",
    "The retail giant plans to close fifty underperforming stores nationwide.",
    "Volunteers planted ten thousand trees to combat local deforestation.",
    "The smartphone manufacturer reported a significant drop in quarterly profits.",
    "A rare solar phenomenon dazzled skywatchers in the northern hemisphere.",
    "The city is implementing a new composting program for all residents.",
    "An international treaty was signed to reduce ocean plastic pollution.",
    "The critically acclaimed novel is being adapted into a television series.",
    "A software glitch caused major delays in the public transit system.",
    "Medical researchers found a potential link between sleep and memory.",
    "The art museum acquired a masterpiece from the early Renaissance period.",
    "A sudden earthquake rattled the coastal city early this morning.",
    "The independent game studio surprised fans with an unexpected sequel.",
    "Supply chain disruptions are causing shortages of essential household goods.",
    "A famous pop star announced a global farewell tour starting next year.",
    "The state legislature passed a controversial bill regarding land use.",
    "Advances in robotics are transforming the manufacturing industry.",
    "A popular social media platform updated its privacy policy again.",
    "The wildlife sanctuary successfully bred an endangered tiger species.",
    "A massive forest fire is threatening several rural communities.",
    "The space agency successfully landed a rover on the lunar south pole.",
    "A local high school student won a prestigious national science fair.",
    "Inflation rates hit a ten-year high despite government interventions.",
    "A new coffee shop chain is rapidly expanding across the country.",
    "The pharmaceutical company received approval for a breakthrough cancer drug.",
    "A massive coral reef bleaching event has scientists deeply concerned.",
    "The veteran quarterback announced his retirement after a stellar career.",
    "A new bypass highway will significantly reduce downtown traffic congestion.",
    "The fashion industry is slowly shifting towards more sustainable materials.",
    "A massive iceberg broke off from the Antarctic ice shelf today.",
    "The national parks service is reporting a record number of summer visitors.",
    "A popular cryptocurrency plummeted following new regulatory announcements.",
    "The city council voted unanimously to ban single-use plastic bags.",
    "A new smartphone app helps users track their daily carbon footprint.",
    "The symphony orchestra performed a stunning tribute to classical composers.",
    "A severe drought is threatening the agricultural output of the region.",
    "The defense department unveiled a new fleet of stealth fighter jets.",
    "A prominent billionaire pledged to donate half of their wealth to charity.",
    "The university announced a new scholarship program for underprivileged students.",
    "A massive oil spill is wreaking havoc on the local marine ecosystem.",
    "The tech community is mourning the loss of a visionary pioneer.",
    "A new study highlights the psychological impacts of remote work.",
    "The ancient ruins were finally opened to the public after decades of excavation.",
    "A sudden surge in demand caused the ticketing website to crash.",
    "The multinational corporation is facing a massive antitrust lawsuit.",
    "A rare genetic mutation was found to provide immunity to certain diseases.",
    "The culinary world is mourning the passing of a legendary French chef.",
    "A new residential complex aims to provide affordable housing for young families.",
    "The weather service issued a tornado warning for the western counties.",
    "A breakthrough in fusion energy could provide limitless clean power.",
    "The national soccer team advanced to the finals after a thrilling penalty shootout.",
    "A popular diet trend has been heavily criticized by nutrition experts.",
    "The automotive industry is facing a severe shortage of semiconductor chips.",
    "A newly launched satellite will monitor global weather patterns in real-time.",
    "The historic bridge was illuminated to celebrate the city's bicentennial.",
    "A leading economist predicted a mild recession in the upcoming fiscal year.",
    "The regional hospital is expanding its pediatric and maternity wards.",
    "A devastating hurricane caused billions of dollars in property damage.",
    "The tech giant is facing backlash over its controversial algorithmic changes.",
    "A newly discovered exoplanet might have the right conditions for life.",
    "The local library received a massive donation of rare historical manuscripts.",
    "A popular fitness tracker was recalled due to potential overheating issues.",
    "The international space station is preparing for a crew rotation next week.",
    "A groundbreaking architectural project uses recycled materials for construction.",
    "The gold standard was briefly debated at the international economic forum.",
    "A new psychological thriller movie topped the box office this weekend.",
    "The manufacturing sector saw unexpected growth in the last quarter.",
    "A prominent human rights activist received a prestigious global award.",
    "The city's annual marathon attracted over fifty thousand participants.",
    "A new deep-sea submersible reached the bottom of the Mariana Trench.",
    "The aviation industry is investing heavily in sustainable aviation fuels.",
    "A massive protest erupted over proposed changes to the pension system.",
    "The beloved children's author released a highly anticipated new book.",
    "A sudden power outage left half the city in darkness for several hours.",
    "The latest operating system update includes several new security features.",
    "A newly established marine reserve aims to protect vulnerable ocean habitats.",
    "The global supply of critical minerals is becoming a geopolitical focal point."
]

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(sentences)

points = []
for i, embedding in enumerate(embeddings):
    points.append(PointStruct(id = i, vector = embedding, payload = {"sentence" : sentences[i]}))

success = client.upsert(
    "sample_100_points",
    wait = True,
    points = points
)

print(success)