from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import httpx
import os
from dotenv import load_dotenv
from typing import List, Optional

load_dotenv()  # Load API key from .env

app = FastAPI()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

class Ingredient(BaseModel):
    name: str
    quantity: str

class IngredientsRequest(BaseModel):
    ingredients: List[Ingredient]

class RecipeResponse(BaseModel):
    message: str
    can_make_recipe: bool
    suggestions: Optional[str] = None

@app.post("/generate-recipe", response_model=RecipeResponse)
async def generate_recipe(request: IngredientsRequest):
    if not request.ingredients:
        raise HTTPException(status_code=400, detail="No ingredients provided")

    if not OPENAI_API_KEY:
        raise HTTPException(status_code=500, detail="OpenAI API key not configured")

    ingredients_list = ", ".join([f"{ing.quantity} {ing.name}" for ing in request.ingredients])

    prompt = f"""You are a helpful recipe assistant. Given the following ingredients: {ingredients_list}

Please do the following:
1. If you can create a complete recipe with these ingredients, provide the recipe name, ingredients list, and cooking instructions.
2. If you cannot make a complete recipe with these ingredients, state that clearly and suggest what additional ingredients would be needed to make a simple recipe.

Format your response clearly and be practical."""

    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENAI_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "gpt-4o-mini",
                    "messages": [
                        {"role": "system", "content": "You are a helpful recipe assistant that generates recipes based on available ingredients."},
                        {"role": "user", "content": prompt}
                    ],
                },
                timeout=30.0
            )

            if response.status_code != 200:
                error_detail = f"OpenAI API error (status {response.status_code}): {response.text}"
                print(error_detail)  # Log to console
                raise HTTPException(status_code=response.status_code, detail=error_detail)

            result = response.json()
            ai_message = result["choices"][0]["message"]["content"]

            # Determine if a recipe can be made based on the response
            can_make = "cannot" not in ai_message.lower() and "can't" not in ai_message.lower() and "need" not in ai_message.lower()[:100]

            return RecipeResponse(
                message=ai_message,
                can_make_recipe=can_make,
                suggestions=ai_message if not can_make else None
            )

    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Request to OpenAI timed out")
    except HTTPException:
        raise
    except Exception as e:
        error_msg = f"An error occurred: {str(e)}"
        print(error_msg)  # Log to console
        import traceback
        traceback.print_exc()  # Print full traceback
        raise HTTPException(status_code=500, detail=error_msg)
