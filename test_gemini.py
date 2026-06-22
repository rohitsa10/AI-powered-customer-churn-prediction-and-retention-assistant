import os
import traceback

from dotenv import load_dotenv

import google.generativeai as genai

# 1) Explicitly load backend/.env
load_dotenv("backend/.env")

api_key = os.getenv("GEMINI_API_KEY")

# 2) Debugging output (mask key)
if not api_key:
    print("GEMINI_API_KEY not found in backend/.env")
else:
    masked = api_key[:6] + "..." + api_key[-4:] if len(api_key) > 10 else "***"
    print(f"GEMINI_API_KEY found: {masked}")

try:
    # 4) Verify SDK/model usage
    # google-generativeai uses genai.configure(api_key=...) and GenerativeModel(...)
    genai.configure(api_key=api_key)

    model = genai.GenerativeModel("gemini-2.5-flash")

    print("Sending request...")
    response = model.generate_content("What is customer churn?")
    print("Response received")

    # response.text is typical; also handle other shapes just in case
    text = getattr(response, "text", None)
    if text is None:
        print("Response has no .text; raw response:", response)
    else:
        print(text)
except Exception:
    # 3) Full traceback on Gemini calls
    print("Gemini test failed with an exception:")
    traceback.print_exc()
