from google import genai

client = genai.Client(
    api_key="AQ.Ab8RN6JMcecLCcPr4m7t7qC5fGCaody5-RDAP9Mzh3Vr8fSKUQ"
)

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="What is AI?"
)

print(response.text)