from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import os
import groq
import logging
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Initialize Groq client with error handling
try:
    api_key = os.getenv('GROQ_API_KEY')
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment variables")
    
    groq_client = groq.Groq(api_key=api_key)
    logger.info("✅ Groq client initialized successfully")
except Exception as e:
    logger.error(f"❌ Error initializing Groq client: {str(e)}")
    groq_client = None

# Initialize FastAPI app
app = FastAPI(
    title="Translation API",
    description="AI-powered translation service using Groq's llama-3.3-70b-versatile model",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    """Health check endpoint"""
    status = "healthy" if groq_client else "unhealthy"
    message = "Translation service is running" if groq_client else "Groq client not initialized"
    return {
        "message": message,
        "version": "1.0.0",
        "status": status,
        "supported_languages": ["English", "Spanish", "French", "German", "Italian", "Portuguese", "Russian", "Japanese", "Korean", "Chinese", "Arabic", "Hindi"]
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    status = "healthy" if groq_client else "unhealthy"
    message = "Translation service is running" if groq_client else "Groq client not initialized"
    return {
        "status": status,
        "service": "translation-api",
        "version": "1.0.0",
        "message": message
    }

@app.post("/translate")
async def translate_text(request: Dict[str, Any]):
    """
    Translate text using Groq AI's llama-3.3-70b-versatile model
    
    Request body:
    - text: string (required) - Text to translate
    - target_language: string (required) - Target language for translation
    
    Returns: JSON with translation result
    """
    if not groq_client:
        raise HTTPException(
            status_code=500,
            detail="Groq client not initialized. Check your API key."
        )
    
    try:
        # Validate request data
        if not request or 'text' not in request:
            raise HTTPException(
                status_code=400,
                detail="Text is required"
            )
        
        text = request['text']
        target_language = request.get('target_language', 'English')
        
        # Debug: Log the received target language
        logger.info(f"Received target_language: '{target_language}'")
        logger.info(f"Request data: {request}")
        
        if not text.strip():
            raise HTTPException(
                status_code=400,
                detail="Text cannot be empty"
            )
        
        # Ensure target_language is not empty
        if not target_language or target_language.strip() == '':
            target_language = 'English'
            logger.info(f"Target language was empty, defaulting to: {target_language}")
        
        # Create translation prompt with more explicit instructions
        if target_language == 'Hindi':
            prompt = f"""You are a professional translator. Translate the following text to Hindi. 
            Provide only the translation in Hindi script without any explanations or additional text.
            The translation should be accurate and natural in Hindi.
            
            Text to translate: "{text}"
            
            Translation in Hindi:"""
        else:
            prompt = f"""You are a professional translator. Translate the following text to {target_language}. 
            Provide only the translation without any explanations or additional text.
            The translation should be accurate and natural in {target_language}.
            
            Text to translate: "{text}"
            
            Translation in {target_language}:"""
        
        logger.info(f"Translation prompt: {prompt}")
        
        # Call Groq API
        chat_completion = groq_client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            model="llama-3.3-70b-versatile",
            temperature=0.1,
            max_tokens=2048,
            top_p=1,
            stream=False
        )
        
        # Extract translation from response
        translation = chat_completion.choices[0].message.content.strip()
        
        logger.info(f"Translation result: {translation}")
        
        return JSONResponse(
            status_code=200,
            content={
                'translation': translation,
                'original_text': text,
                'target_language': target_language
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Translation error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Translation failed: {str(e)}"
        )

@app.get("/languages")
async def get_supported_languages():
    """
    Get list of supported languages for translation
    
    Returns: JSON with array of supported languages
    """
    languages = [
        "English", "Spanish", "French", "German", "Italian", "Portuguese", 
        "Russian", "Japanese", "Korean", "Chinese", "Arabic", "Hindi",
        "Dutch", "Swedish", "Norwegian", "Danish", "Finnish", "Polish",
        "Turkish", "Greek", "Hebrew", "Thai", "Vietnamese", "Indonesian",
        "Malay", "Filipino", "Urdu", "Bengali", "Tamil", "Telugu",
        "Marathi", "Gujarati", "Kannada", "Malayalam", "Punjabi",
        "Odia", "Assamese", "Maithili", "Sanskrit"
    ]
    return JSONResponse(
        status_code=200,
        content={'languages': languages}
    )

# For Vercel deployment
if __name__ == "__main__":
    import uvicorn
    
    # Check if GROQ_API_KEY is set
    if not os.getenv('GROQ_API_KEY'):
        logger.warning("Warning: GROQ_API_KEY environment variable is not set!")
        logger.warning("Please set your Groq API key in the .env file")
    else:
        logger.info("✅ GROQ_API_KEY found in environment")
    
    if groq_client:
        logger.info("✅ Backend ready to serve translations")
    else:
        logger.error("❌ Backend will not be able to translate without Groq client")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)