from pydantic import BaseModel
from typing import List

class FoodItem(BaseModel):
    name: str
    calories_kcal: float
    protein_g: float
    fat_g: float
    carbs_g: float
    sugar_g: float
    fiber_g: float
    calcium_mg: float
    iron_mg: float
    vitamin_c_mg: float

class NutritionResponse(BaseModel):
    food_items: List[FoodItem]