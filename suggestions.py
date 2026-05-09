
import json
import google.generativeai as genai
import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

genai.configure(
    api_key=os.getenv("GEMINI_API_KEY")
)



gen_model = genai.GenerativeModel("models/gemini-2.5-flash")

from typing import Any, Dict, List

REQUIRED_FEATURES = {
    "Age",
    "Systolic_BP",
    "Diastolic",
    "BS",
    "Body_Temp",
    "BMI",
    "Previous_Complications",
    "Preexisting_Diabetes",
    "Gestational_Diabetes",
    "Mental_Health",
    "Heart_Rate",
}

SUGGESTION_MAP = {
    "High blood pressure": [
        "Reduce salt intake and check blood pressure daily",
        "Practice gentle walking or prenatal yoga",
        "Stay hydrated and avoid too much caffeine",
    ],
    "High blood sugar": [
        "Choose whole grains and vegetables over sweets",
        "Eat small meals every 3-4 hours",
        "Track blood sugar and share results with your doctor",
    ],
    "High BMI": [
        "Do safe prenatal physical activity like walking",
        "Focus on nutrient-dense foods and balanced portions",
        "Talk with a care team about healthy weight goals",
    ],
    "Gestational diabetes": [
        "Follow the prescribed glucose monitoring plan",
        "Limit added sugars and refined carbohydrates",
        "Include lean protein and fiber with every meal",
    ],
    "Preexisting diabetes": [
        "Keep diabetes medication and glucose checks on schedule",
        "Avoid large portions of carbohydrates at once",
        "Work with your obstetric care team on a meal plan",
    ],
    "Previous complications": [
        "Attend all prenatal visits and share your full history",
        "Manage stress with rest, support, and breathing exercises",
        "Ask your provider for a personalized monitoring plan",
    ],
    "Mental health concerns": [
        "Talk to your care team about how you are feeling",
        "Build a support routine with family or a counselor",
        "Practice gentle relaxation techniques daily",
    ],
    "Fever or infection risk": [
        "Drink plenty of water and rest if you feel unwell",
        "Report any fever or pain to your provider immediately",
        "Avoid crowded or high-risk environments while pregnant",
    ],
}

GENERAL_SUGGESTIONS = [
    "Stay hydrated and keep a regular sleep schedule",
    "Attend all prenatal appointments and ask questions",
    "Eat balanced meals with fruits, vegetables, protein, and whole grains",
]

COMBINATION_WARNINGS = {
    ("High blood pressure", "Fever or infection risk"): (
        "Blood pressure and elevated heart rate/temperature together can be a warning sign; "
        "avoid strenuous activity and contact your provider if symptoms worsen."
    ),
    ("High blood pressure", "High blood sugar"): (
        "Elevated blood pressure with high blood sugar increases strain; "
        "avoid salty and sugary foods and monitor both closely."
    ),
    ("High blood pressure", "Mental health concerns"): (
        "Stress and blood pressure are linked; "
        "practice calming breathing and get extra rest today."
    ),
    ("High BMI", "High blood sugar"): (
        "High BMI with elevated blood sugar suggests extra caution; "
        "keep meals balanced and avoid large carbohydrate portions."
    ),
}

def identify_combination_alerts(factors: List[str]) -> List[str]:
    alerts: List[str] = []
    factor_set = set(factors)

    for combo, warning in COMBINATION_WARNINGS.items():
        if set(combo).issubset(factor_set):
            alerts.append(warning)

    return alerts

def normalize_key(key: str) -> str:
    return key.strip().replace(" ", "_")

def validate_input(data: Dict[str, Any]) -> Dict[str, Any]:
    normalized = {normalize_key(k): v for k, v in data.items()}
    missing = {normalize_key(key) for key in REQUIRED_FEATURES} - set(normalized)
    if missing:
        raise ValueError(f"Missing required input features: {sorted(missing)}")
    return normalized

def identify_factors(data: Dict[str, Any]) -> List[str]:
    systolic = float(data.get("Systolic_BP", 0))
    diastolic = float(data.get("Diastolic", 0))
    bs = float(data.get("BS", 0))
    bmi = float(data.get("BMI", 0))
    body_temp = float(data.get("Body_Temp", 0))
    heartrate = float(data.get("Heart_Rate", 0))

    factors: List[str] = []
    if systolic > 130 or diastolic > 85:
        factors.append("High blood pressure")
    if bs > 100:
        factors.append("High blood sugar")
    if bmi >= 25:
        factors.append("High BMI")
    if data.get("Gestational_Diabetes") == 1:
        factors.append("Gestational diabetes")
    if data.get("Preexisting_Diabetes") == 1:
        factors.append("Preexisting diabetes")
    if data.get("Previous_Complications") == 1:
        factors.append("Previous complications")
    if data.get("Mental_Health") == 1:
        factors.append("Mental health concerns")
    if body_temp >= 100.4 or heartrate > 100:
        factors.append("Fever or infection risk")
    return factors

def generate_suggestions(data: Dict[str, Any]) -> Dict[str, Any]:
    normalized = validate_input(data)
    factors = identify_factors(normalized)

    suggestions_by_factor = []
    seen = set()

    for factor in factors:
        factor_suggestions = []
        for suggestion in SUGGESTION_MAP.get(factor, []):
            if suggestion not in seen:
                factor_suggestions.append(suggestion)
                seen.add(suggestion)
        if factor_suggestions:
            suggestions_by_factor.append({
                "factor": factor,
                "suggestions": factor_suggestions,
            })

    if not suggestions_by_factor:
        return {
            "identified_factors": factors,
            "suggestions_by_factor": [],
            "general_suggestions": [
                "Your current values appear stable; keep up with regular prenatal care.",
                "Keep tracking your vital signs and share any changes with your provider.",
            ],
            "strict_alerts": [],
        }

    general_suggestions = [
        suggestion
        for suggestion in GENERAL_SUGGESTIONS
        if suggestion not in seen
    ]
    strict_alerts = identify_combination_alerts(factors)
    return {
        "identified_factors": factors,
        "suggestions_by_factor": suggestions_by_factor,
        "general_suggestions": general_suggestions[:3],
        "strict_alerts": strict_alerts,
    }

sample = {
        "Age": 30,
        "Systolic_BP": 140,
        "Diastolic": 90,
        "BS": 110,
        "Body_Temp": 99,
        "BMI": 28,
        "Previous_Complications": 1,
        "Preexisting_Diabetes": 0,
        "Gestational_Diabetes": 1,
        "Mental_Health": 0,
        "Heart_Rate": 85,
    }

result = generate_suggestions(sample)
print("Result:", result)






def extract_json_from_response(response_text: str) -> Dict[str, Any]:
    """Extract JSON from response, handling potential markdown formatting."""
    text = response_text.strip()
    
    # Remove markdown code block if present
    if text.startswith("```json"):
        text = text[7:]  # Remove ```json
    elif text.startswith("```"):
        text = text[3:]  # Remove ```
    
    if text.endswith("```"):
        text = text[:-3]  # Remove trailing ```
    
    return json.loads(text.strip())


def gen_food_recommendations(
    factors,
    vegetarian=True,
    trimester=2,
    max_retries=3
):

    if not factors:
        return {
            "foods_to_eat": [],
            "foods_to_avoid": [],
            "healthy_snacks": [],
            "healthy_drinks": []
        }

    diet_type = (
        "vegetarian"
        if vegetarian
        else "non-vegetarian"
    )

    factors_text = ", ".join(factors)

    restrictions = []

    if "High blood sugar" in factors:
        restrictions.append(
            "Avoid sugary foods and refined carbohydrates"
        )

    if "High blood pressure" in factors:
        restrictions.append(
            "Avoid salty packaged foods"
        )

    if "High BMI" in factors:
        restrictions.append(
            "Avoid fried and calorie-dense foods"
        )

    restriction_text = "\n".join(restrictions) if restrictions else "None"

    prompt = f"""You MUST respond with ONLY a valid JSON object, no markdown, no extra text.

Generate pregnancy-safe diet recommendations for:
- Diet type: {diet_type}
- Trimester: {trimester}
- Risk factors: {factors_text}

Dietary restrictions:
{restriction_text}

IMPORTANT: Return ONLY this JSON structure with no markdown formatting or extra text:
{{
  "foods_to_eat": ["string", "string"],
  "foods_to_avoid": ["string", "string"],
  "healthy_snacks": ["string", "string"],
  "healthy_drinks": ["string", "string"]
}}"""

    for attempt in range(max_retries):
        try:
            response = gen_model.generate_content(
                prompt,
                generation_config={
                    "response_mime_type": "application/json",
                    "temperature": 0.2  # Lower temperature for more consistent JSON
                }
            )

            # Extract and parse JSON
            parsed = extract_json_from_response(response.text)
            
            # Validate structure
            required_keys = {"foods_to_eat", "foods_to_avoid", "healthy_snacks", "healthy_drinks"}
            if not all(key in parsed for key in required_keys):
                raise ValueError(f"Missing required keys. Got: {set(parsed.keys())}")
            
            # Ensure all values are lists
            for key in required_keys:
                if not isinstance(parsed[key], list):
                    parsed[key] = [str(parsed[key])]

            return parsed

        except json.JSONDecodeError as e:
            if attempt == max_retries - 1:
                # Last attempt failed, return error response
                return {
                    "error": f"Failed to parse JSON after {max_retries} attempts",
                    "foods_to_eat": [],
                    "foods_to_avoid": [],
                    "healthy_snacks": [],
                    "healthy_drinks": []
                }
            continue
        
        except Exception as e:
            if attempt == max_retries - 1:
                return {
                    "error": str(e),
                    "foods_to_eat": [],
                    "foods_to_avoid": [],
                    "healthy_snacks": [],
                    "healthy_drinks": []
                }
            continue

