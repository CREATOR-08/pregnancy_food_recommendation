from fastapi import FastAPI
from pydantic import BaseModel

from suggestions import (
    generate_suggestions,
    gen_food_recommendations
)

app = FastAPI()


class PatientData(BaseModel):

    Age: int
    Systolic_BP: float
    Diastolic: float
    BS: float
    Body_Temp: float
    BMI: float

    Previous_Complications: int
    Preexisting_Diabetes: int
    Gestational_Diabetes: int
    Mental_Health: int

    Heart_Rate: float

    vegetarian: bool = True
    trimester: int = 2


@app.get("/")
def home():

    return {
        "message": "Pregnancy Suggestion API Running"
    }


@app.post("/predict")
def predict(data: PatientData):

    data_dict = data.dict()

    suggestion_result = generate_suggestions(data_dict)

    ai_food = gen_food_recommendations(
        suggestion_result["identified_factors"],
        vegetarian=data_dict["vegetarian"],
        trimester=data_dict["trimester"]
    )

    return {

        "identified_factors":
        suggestion_result["identified_factors"],

        "suggestions_by_factor":
        suggestion_result["suggestions_by_factor"],

        "general_suggestions":
        suggestion_result["general_suggestions"],

        "strict_alerts":
        suggestion_result["strict_alerts"],

        "food_recommendations":
        ai_food,

        "disclaimer":
        "This system is informational and not a substitute for medical advice."
    }