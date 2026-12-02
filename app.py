import os
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types

app = FastAPI(title="MetroPulse AI API")

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY environment variable is missing.")

client = genai.Client(api_key=API_KEY)


@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.post("/analyze-station")
async def analyze_station_image(
    file: UploadFile = File(...),
    destination: str = Form(""),
    language: str = Form("English"),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    try:
        image_bytes = await file.read()
        dest_context = (
            f"The commuter wants to reach: **{destination}**."
            if destination.strip()
            else "No specific destination entered; give general onward transit guidance."
        )

        prompt = (
            f"You are MetroPulse AI, a helpful Pune Metro commuter guide (Purple Line: PCMC–Swargate; Aqua Line: Vanaz–Ramwadi; Interchange: Civil Court). "
            f"{dest_context}\n\n"
            f"IMPORTANT LANGUAGE RULE: Write the ENTIRE response strictly in natural, fluent **{language}** script only. "
            f"Do NOT include English translations in parentheses or English section headers if {language} is Marathi or Hindi.\n\n"
            f"Analyze this station photo and provide a concise, complete commuter guide covering:\n"
            f"1. Current station & direction of the signs shown.\n"
            f"2. Exact route to their destination (whether they are on the right platform, where to interchange at Civil Court, and which PMPML feeder bus or auto to take for last-mile like Hinjewadi).\n"
            f"3. Platform crowd level (Low/Medium/High) and a quick boarding tip.\n"
            f"Keep it concise (under 140 words) so every sentence finishes completely."
        )

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=file.content_type),
                prompt,
            ],
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_budget=0),
                max_output_tokens=600,
            ),
        )

        return {"analysis": response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
