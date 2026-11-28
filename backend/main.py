from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
import sys
from pathlib import Path

# reroute to /src folder 
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from recommender import (
    MIN_MANUAL_RATINGS,
    get_recommendations,
    get_recommendations_from_list,
    search_movies,
)

app = FastAPI()

# Comma-separated list of allowed origins
# Defaults to the local Vite dev server so local dev is unaffected.
allowed_origins = os.environ.get("ALLOWED_ORIGIN", "http://localhost:5173").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"Hello": "World"}

@app.post("/recommend")
async def recommend(file: UploadFile = File(...), top_n: int = 10):
    os.makedirs("../data/uploads", exist_ok=True)

    upload_path = f"../data/uploads/{file.filename}"

    with open(upload_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    recommendations = get_recommendations(upload_path, top_n)

    return {
        "filename": file.filename,
        "message": "File received successfully!",
        "recommendations": recommendations
    }

class ManualRating(BaseModel):
    movie_idx: int
    rating: float


class ManualRatingsRequest(BaseModel):
    ratings: list[ManualRating]
    top_n: int = 10


# Ratings entered on the site, for people who don't use Letterboxd
@app.post("/recommend/manual")
def recommend_manual(request: ManualRatingsRequest):
    if len(request.ratings) < MIN_MANUAL_RATINGS:
        raise HTTPException(
            status_code=400,
            detail=f"Please rate at least {MIN_MANUAL_RATINGS} movies.",
        )

    recommendations = get_recommendations_from_list(
        [rating.model_dump() for rating in request.ratings],
        request.top_n,
    )

    return {"recommendations": recommendations}


# Title autocomplete for manual rating entry
@app.get("/movies/search")
def movie_search(q: str = ""):
    return {"results": search_movies(q)}
