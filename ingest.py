import os
import pandas as pd
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document

# Load API keys from .env file
load_dotenv()

print("🚀 Starting data ingestion...")

# Step 1: Read the CSV file
print("📊 Reading medical device data...")
df = pd.read_csv("data/medical_device_manuals_dataset.csv")
print(f"✅ Loaded {len(df)} medical devices!")

# Step 2: Convert each row into a Document
print("📝 Converting rows to documents...")
documents = []
for idx, row in df.iterrows():
    content = f"""
    Device Name: {row['Device_Name']}
    Model: {row['Model_Number']}
    Manufacturer: {row['Manufacturer']}
    Device Class: {row['Device_Class']}
    Patient Population: {row['Patient_Population']}
    Indications for Use: {row['Indications_for_Use']}
    Contraindications: {row['Contraindications']}
    Sterilization Method: {row['Sterilization_Method']}
    Device Lifetime: {row['Device_Lifetime_Years']} years
    """
    
    doc = Document(
        page_content=content,
        metadata={
            "device_name": str(row['Device_Name']),
            "manufacturer": str(row['Manufacturer']),
            "device_class": str(row['Device_Class']),
        }
    )
    documents.append(doc)

print(f"✅ Created {len(documents)} documents!")

# Step 3: Create embeddings and store in ChromaDB
print("🧠 Creating embeddings...")
print("⏳ This may take 1-2 minutes...")

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory="./chroma_db",
    collection_name="medical_devices"
)

print("🎉 SUCCESS! Data is now in ChromaDB!")
print(f"📦 Stored {len(documents)} medical devices")