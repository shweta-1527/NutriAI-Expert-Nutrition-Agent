"""
NutriAI — Multi-Agent Nutrition Application
============================================
Agents
------
  1. NutritionKnowledgeAgent  – food database lookups, macro/micro estimates
  2. DietRecommendationAgent  – personalised meal plans & swap suggestions
  3. HealthAdvisoryAgent      – preventive health strategies per condition
  4. FoodLogAgent             – daily food log, RDA comparison, gap analysis

Powered by IBM watsonx.ai  (ibm-granite/granite-3-3-8b-instruct or any
                             available foundation model in your project)
"""

from __future__ import annotations

import json
import os
import textwrap
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

# ---------------------------------------------------------------------------
# IBM watsonx.ai client
# ---------------------------------------------------------------------------
try:
    from ibm_watsonx_ai import APIClient, Credentials
    from ibm_watsonx_ai.foundation_models import ModelInference
    from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
    WATSONX_AVAILABLE = True
except ImportError:
    WATSONX_AVAILABLE = False

load_dotenv()

console = Console()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
WATSONX_URL     = os.getenv("WATSONX_URL",     "https://us-south.ml.cloud.ibm.com")
WATSONX_APIKEY  = os.getenv("WATSONX_APIKEY",  "")
WATSONX_PROJECT = os.getenv("WATSONX_PROJECT_ID", "")
MODEL_ID        = os.getenv("WATSONX_MODEL_ID", "ibm/granite-3-3-8b-instruct")

GEN_PARAMS = {
    GenParams.DECODING_METHOD: "greedy",
    GenParams.MAX_NEW_TOKENS:  1024,
    GenParams.TEMPERATURE:     0.7,
    GenParams.REPETITION_PENALTY: 1.1,
} if WATSONX_AVAILABLE else {}


# ---------------------------------------------------------------------------
# Pydantic data models
# ---------------------------------------------------------------------------

class UserProfile(BaseModel):
    """Demographic and health information about the user."""
    name:            str   = Field(default="User")
    age:             int   = Field(ge=1, le=120)
    gender:          str   = Field(pattern="^(male|female|other)$")
    weight_kg:       float = Field(gt=0)
    height_cm:       float = Field(gt=0)
    activity_level:  str   = Field(default="moderately_active",
                                   description="sedentary | lightly_active | moderately_active | very_active")
    goal:            str   = Field(default="maintenance",
                                   description="weight_loss | maintenance | muscle_gain | medical_management")
    health_conditions: List[str] = Field(default_factory=list,
                                         description="e.g. ['pre-diabetes', 'anemia', 'hypertension']")
    allergies:        List[str] = Field(default_factory=list,
                                        description="e.g. ['lactose', 'gluten', 'nuts']")
    diet_preference:  str = Field(default="omnivore",
                                  description="omnivore | vegetarian | vegan | flexitarian | pescatarian")

    @property
    def bmi(self) -> float:
        return round(self.weight_kg / ((self.height_cm / 100) ** 2), 1)

    @property
    def bmi_category(self) -> str:
        b = self.bmi
        if b < 18.5:   return "Underweight"
        elif b < 25:   return "Normal weight"
        elif b < 30:   return "Overweight"
        else:          return "Obese"

    @property
    def tdee(self) -> int:
        """Total Daily Energy Expenditure using Mifflin-St Jeor + activity multiplier."""
        if self.gender == "male":
            bmr = 10 * self.weight_kg + 6.25 * self.height_cm - 5 * self.age + 5
        else:
            bmr = 10 * self.weight_kg + 6.25 * self.height_cm - 5 * self.age - 161

        multipliers = {
            "sedentary":         1.2,
            "lightly_active":    1.375,
            "moderately_active": 1.55,
            "very_active":       1.725,
        }
        mult = multipliers.get(self.activity_level, 1.55)
        base = int(bmr * mult)

        adjustments = {"weight_loss": -300, "muscle_gain": +300, "maintenance": 0, "medical_management": -150}
        return base + adjustments.get(self.goal, 0)


class MealItem(BaseModel):
    """A single food item within a meal."""
    name:     str
    quantity: str = Field(description="e.g. '1 cup', '200g', '2 slices'")


class Meal(BaseModel):
    """A logged meal (breakfast / lunch / dinner / snack)."""
    meal_type: str  = Field(description="breakfast | lunch | dinner | snack")
    items:     List[MealItem]
    time:      Optional[str] = None


class DailyLog(BaseModel):
    """Full day of meals for a user."""
    date:  str = Field(default="today")
    meals: List[Meal]


# ---------------------------------------------------------------------------
# watsonx.ai helper
# ---------------------------------------------------------------------------

@dataclass
class WatsonxClient:
    """Thin wrapper around IBM watsonx.ai ModelInference."""
    model: Any = field(default=None, init=False)
    available: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if not WATSONX_AVAILABLE:
            console.print("[yellow]⚠  ibm-watsonx-ai not installed — using fallback responses.[/yellow]")
            return
        if not WATSONX_APIKEY or not WATSONX_PROJECT:
            console.print("[yellow]⚠  WATSONX_APIKEY / WATSONX_PROJECT_ID not set — using fallback responses.[/yellow]")
            return
        try:
            credentials = Credentials(url=WATSONX_URL, api_key=WATSONX_APIKEY)
            self.model = ModelInference(
                model_id=MODEL_ID,
                credentials=credentials,
                project_id=WATSONX_PROJECT,
                params=GEN_PARAMS,
            )
            self.available = True
            console.print(f"[green]✓  Connected to watsonx.ai · model: {MODEL_ID}[/green]")
        except Exception as exc:
            console.print(f"[red]✗  watsonx.ai connection failed: {exc}[/red]")

    def generate(self, prompt: str, fallback: str = "") -> str:
        if not self.available or self.model is None:
            return fallback
        try:
            response = self.model.generate_text(prompt=prompt)
            return response.strip() if response else fallback
        except Exception as exc:
            console.print(f"[red]LLM error: {exc}[/red]")
            return fallback


# ---------------------------------------------------------------------------
# Base Agent
# ---------------------------------------------------------------------------

class BaseAgent:
    """Shared base for all nutrition agents."""
    name: str = "BaseAgent"

    def __init__(self, client: WatsonxClient) -> None:
        self.client = client

    def _prompt(self, system: str, user: str) -> str:
        """Build a simple system+user prompt for instruction-tuned models."""
        return (
            f"<|system|>\n{system.strip()}\n<|user|>\n{user.strip()}\n<|assistant|>\n"
        )

    def run(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Agent 1 — Nutrition Knowledge Agent
# ---------------------------------------------------------------------------

class NutritionKnowledgeAgent(BaseAgent):
    """
    Estimates calories, macronutrients, and key micronutrients for a
    list of food items.  Returns a structured nutrition summary.
    """
    name = "NutritionKnowledgeAgent"

    SYSTEM_PROMPT = textwrap.dedent("""\
        You are an expert nutritionist and food scientist with access to a comprehensive
        food composition database (USDA FoodData Central equivalent).

        When given a list of food items with quantities, respond ONLY with a valid JSON
        object in the following structure — no prose, no markdown fences:

        {
          "items": [
            {
              "name": "<food name>",
              "quantity": "<quantity>",
              "calories_kcal": <number>,
              "protein_g": <number>,
              "carbs_g": <number>,
              "fat_g": <number>,
              "fiber_g": <number>,
              "key_micronutrients": {"<nutrient>": "<amount+unit>"}
            }
          ],
          "totals": {
            "calories_kcal": <number>,
            "protein_g": <number>,
            "carbs_g": <number>,
            "fat_g": <number>,
            "fiber_g": <number>
          },
          "nutrition_notes": "<2-3 sentence evidence-based observation about this meal>"
        }

        Use realistic, research-based values. If quantity is vague, use a typical serving.
    """)

    def run(self, meal: Meal) -> Dict[str, Any]:
        items_text = "\n".join(
            f"- {item.quantity} of {item.name}" for item in meal.items
        )
        user_msg = f"Meal type: {meal.meal_type}\nFood items:\n{items_text}"

        fallback = self._fallback_nutrition(meal)
        prompt = self._prompt(self.SYSTEM_PROMPT, user_msg)
        raw = self.client.generate(prompt, fallback=json.dumps(fallback))

        try:
            # Strip any accidental markdown fences
            cleaned = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return fallback

    # ------------------------------------------------------------------
    # Static fallback so the app always works without an LLM connection
    # ------------------------------------------------------------------
    @staticmethod
    def _fallback_nutrition(meal: Meal) -> Dict[str, Any]:
        """Rough heuristic estimate when LLM is unavailable."""
        PER_ITEM_EST = {"calories_kcal": 150, "protein_g": 6, "carbs_g": 18, "fat_g": 5, "fiber_g": 2}
        items_out = []
        for item in meal.items:
            entry = {"name": item.name, "quantity": item.quantity, **PER_ITEM_EST,
                     "key_micronutrients": {"Iron": "2mg", "Vitamin C": "10mg"}}
            items_out.append(entry)
        n = len(meal.items)
        totals = {k: round(PER_ITEM_EST[k] * n, 1) for k in PER_ITEM_EST}
        return {
            "items": items_out,
            "totals": totals,
            "nutrition_notes": (
                "Fallback estimate — connect watsonx.ai for accurate values. "
                "Ensure dietary variety for balanced nutrition."
            ),
        }


# ---------------------------------------------------------------------------
# Agent 2 — Diet Recommendation Agent
# ---------------------------------------------------------------------------

class DietRecommendationAgent(BaseAgent):
    """
    Generates a personalised 1-day meal plan and targeted meal-swap
    suggestions based on the user profile and any dietary gaps identified.
    """
    name = "DietRecommendationAgent"

    SYSTEM_PROMPT = textwrap.dedent("""\
        You are a registered dietitian specialising in personalised nutrition.
        Given a user profile and daily calorie/macro targets, create a structured
        1-day meal plan with 3 main meals + 2 snacks.

        Respond ONLY with a valid JSON object (no prose, no markdown fences):

        {
          "meal_plan": [
            {
              "meal_type": "<Breakfast|Mid-Morning Snack|Lunch|Afternoon Snack|Dinner>",
              "time_suggestion": "<e.g. 7:00 AM>",
              "estimated_kcal": <number>,
              "items": ["<food + quantity>", ...],
              "nutrition_highlight": "<1 sentence why this meal fits the profile>"
            }
          ],
          "daily_totals": {"calories_kcal": <n>, "protein_g": <n>, "carbs_g": <n>, "fat_g": <n>},
          "plan_rationale": "<2-3 sentences explaining overall strategy for this profile>"
        }

        Strictly respect allergies, diet preference, health conditions, and calorie target.
        Prefer whole foods. Include culturally neutral options unless specified.
    """)

    def run(self, profile: UserProfile) -> Dict[str, Any]:
        user_msg = textwrap.dedent(f"""\
            Name: {profile.name}
            Age/Gender: {profile.age} / {profile.gender}
            Weight/Height: {profile.weight_kg} kg / {profile.height_cm} cm
            BMI: {profile.bmi} ({profile.bmi_category})
            Goal: {profile.goal}
            Activity: {profile.activity_level}
            Daily calorie target: {profile.tdee} kcal
            Health conditions: {', '.join(profile.health_conditions) or 'none'}
            Allergies: {', '.join(profile.allergies) or 'none'}
            Diet preference: {profile.diet_preference}
        """)

        fallback = self._fallback_plan(profile)
        prompt = self._prompt(self.SYSTEM_PROMPT, user_msg)
        raw = self.client.generate(prompt, fallback=json.dumps(fallback))

        try:
            cleaned = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return fallback

    @staticmethod
    def _fallback_plan(profile: UserProfile) -> Dict[str, Any]:
        target = profile.tdee
        plan = [
            {"meal_type": "Breakfast", "time_suggestion": "7:00 AM",
             "estimated_kcal": round(target * 0.25),
             "items": ["Oatmeal (60g) with almond milk", "Mixed berries (80g)", "1 boiled egg"],
             "nutrition_highlight": "High-fibre, low-GI start with quality protein."},
            {"meal_type": "Mid-Morning Snack", "time_suggestion": "10:30 AM",
             "estimated_kcal": round(target * 0.10),
             "items": ["1 medium apple", "1 tbsp almond butter"],
             "nutrition_highlight": "Slow-release energy to prevent blood sugar dip."},
            {"meal_type": "Lunch", "time_suggestion": "1:00 PM",
             "estimated_kcal": round(target * 0.30),
             "items": ["Lentil & spinach soup (1.5 cups)", "Whole wheat pita (1 medium)",
                       "Cucumber-tomato salad with olive oil & lemon"],
             "nutrition_highlight": "Iron-rich legumes paired with vitamin C for absorption."},
            {"meal_type": "Afternoon Snack", "time_suggestion": "4:00 PM",
             "estimated_kcal": round(target * 0.08),
             "items": ["Mixed nuts (25g): almonds, walnuts"],
             "nutrition_highlight": "Omega-3 and magnesium to sustain energy."},
            {"meal_type": "Dinner", "time_suggestion": "7:00 PM",
             "estimated_kcal": round(target * 0.27),
             "items": ["Grilled salmon (120g) or tofu (150g)",
                       "Steamed broccoli + carrots (1 cup)", "Quinoa (80g dry)"],
             "nutrition_highlight": "Complete protein and Omega-3 for recovery and heart health."},
        ]
        total_kcal = sum(m["estimated_kcal"] for m in plan)
        return {
            "meal_plan": plan,
            "daily_totals": {"calories_kcal": total_kcal, "protein_g": 105,
                             "carbs_g": 200, "fat_g": 46},
            "plan_rationale": (
                f"This {target}-kcal plan supports {profile.goal.replace('_', ' ')} "
                f"for a {profile.bmi_category.lower()} individual following a "
                f"{profile.diet_preference} diet. Focus is on low-GI whole foods, "
                "adequate iron, and anti-inflammatory omega-3 fats."
            ),
        }


# ---------------------------------------------------------------------------
# Agent 3 — Health Advisory Agent
# ---------------------------------------------------------------------------

class HealthAdvisoryAgent(BaseAgent):
    """
    Produces preventive health strategies, condition-specific dietary
    guidance, and micronutrient deficiency corrections based on a user's
    health profile and their daily nutrition intake.
    """
    name = "HealthAdvisoryAgent"

    SYSTEM_PROMPT = textwrap.dedent("""\
        You are a preventive nutrition specialist and health advisor.
        Given a user health profile and their estimated micronutrient intake (as % of RDA),
        return ONLY a valid JSON object:

        {
          "condition_strategies": [
            {
              "condition": "<condition name>",
              "key_focus": "<brief focus>",
              "recommended_foods": ["<food>", ...],
              "foods_to_limit": ["<food>", ...],
              "evidence_tip": "<1 sentence evidence-based tip>"
            }
          ],
          "deficiency_alerts": [
            {
              "nutrient": "<name>",
              "rda_coverage_pct": <number>,
              "severity": "optimal|near_target|low|deficient",
              "correction": "<specific food-based correction>"
            }
          ],
          "top_health_tips": ["<actionable tip>", ...],
          "medical_disclaimer": "Always consult a registered dietitian or physician before making significant dietary changes."
        }

        Base all advice on current evidence-based dietary guidelines (WHO, CDC, NHS).
        Keep language clear and actionable. Do not prescribe medication.
    """)

    # Reference RDA values (simplified, adult average)
    RDA = {
        "Iron":        {"rda": 15, "unit": "mg",  "gender_adj": {"female": 18, "male": 8}},
        "Vitamin D":   {"rda": 600, "unit": "IU"},
        "Calcium":     {"rda": 1000, "unit": "mg"},
        "Vitamin C":   {"rda": 75, "unit": "mg",  "gender_adj": {"male": 90}},
        "Vitamin B12": {"rda": 2.4, "unit": "mcg"},
        "Magnesium":   {"rda": 320, "unit": "mg",  "gender_adj": {"male": 400}},
        "Folate":      {"rda": 400, "unit": "mcg"},
        "Zinc":        {"rda": 8, "unit": "mg",   "gender_adj": {"male": 11}},
        "Omega-3":     {"rda": 1.1, "unit": "g",  "gender_adj": {"male": 1.6}},
        "Potassium":   {"rda": 2600, "unit": "mg", "gender_adj": {"male": 3400}},
    }

    def run(self, profile: UserProfile,
            estimated_micronutrients: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        Parameters
        ----------
        profile                  : UserProfile
        estimated_micronutrients : dict of {nutrient_name: intake_value} — optional
        """
        # Build a simple RDA coverage dict if micronutrient data provided
        rda_coverage: Dict[str, float] = {}
        if estimated_micronutrients:
            for nutrient, intake in estimated_micronutrients.items():
                ref = self.RDA.get(nutrient)
                if ref:
                    rda_val = ref.get("gender_adj", {}).get(profile.gender, ref["rda"])
                    rda_coverage[nutrient] = round(intake / rda_val * 100, 1)

        user_msg = textwrap.dedent(f"""\
            User: {profile.name}, {profile.age}y {profile.gender}, {profile.diet_preference} diet
            Health conditions: {', '.join(profile.health_conditions) or 'none'}
            Allergies: {', '.join(profile.allergies) or 'none'}
            Goal: {profile.goal}
            BMI: {profile.bmi} ({profile.bmi_category})
            RDA coverage (%): {json.dumps(rda_coverage) if rda_coverage else 'not provided'}
        """)

        fallback = self._fallback_advisory(profile, rda_coverage)
        prompt = self._prompt(self.SYSTEM_PROMPT, user_msg)
        raw = self.client.generate(prompt, fallback=json.dumps(fallback))

        try:
            cleaned = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return fallback

    @staticmethod
    def _fallback_advisory(profile: UserProfile,
                           rda_coverage: Dict[str, float]) -> Dict[str, Any]:
        strategies = []
        condition_map = {
            "pre-diabetes": {
                "key_focus": "Low GI, fibre, portion control",
                "recommended_foods": ["Lentils", "Oats", "Leafy greens", "Berries", "Nuts"],
                "foods_to_limit": ["White rice", "Sugary drinks", "Refined bread"],
                "evidence_tip": "Replacing refined carbs with high-fibre alternatives reduces HbA1c by up to 0.5%.",
            },
            "anemia": {
                "key_focus": "Iron + vitamin C pairing",
                "recommended_foods": ["Spinach", "Lentils", "Fortified cereals", "Pumpkin seeds"],
                "foods_to_limit": ["Coffee/tea with meals", "Excess calcium with iron sources"],
                "evidence_tip": "Pairing non-haem iron with 50 mg vitamin C increases absorption by up to 67%.",
            },
            "hypertension": {
                "key_focus": "DASH diet, low sodium",
                "recommended_foods": ["Bananas", "Sweet potatoes", "Beets", "Salmon", "Oats"],
                "foods_to_limit": ["Salty snacks", "Canned soups", "Processed meat"],
                "evidence_tip": "The DASH diet can lower systolic blood pressure by 8–14 mmHg.",
            },
            "obesity": {
                "key_focus": "Caloric deficit, satiety foods",
                "recommended_foods": ["Lean protein", "Vegetables", "Legumes", "Water-rich foods"],
                "foods_to_limit": ["Ultra-processed food", "Fried items", "Alcohol"],
                "evidence_tip": "A 500 kcal/day deficit produces ~0.5 kg/week fat loss sustainably.",
            },
        }
        for cond in profile.health_conditions:
            key = cond.lower().strip()
            if key in condition_map:
                strategies.append({"condition": cond, **condition_map[key]})

        deficiency_alerts = []
        for nutrient, pct in rda_coverage.items():
            if pct < 60:
                sev = "deficient"
            elif pct < 80:
                sev = "low"
            elif pct < 95:
                sev = "near_target"
            else:
                sev = "optimal"
            deficiency_alerts.append({
                "nutrient": nutrient,
                "rda_coverage_pct": pct,
                "severity": sev,
                "correction": f"Increase dietary sources of {nutrient} or consult your doctor about supplementation.",
            })

        tips = [
            "Eat the rainbow daily — aim for 5+ colours of vegetables and fruits.",
            "Prioritise 20–30 g protein at breakfast to reduce hunger hormones.",
            "Stay hydrated: 2.5–3 L water/day; drink a glass before each meal.",
            "Soak and sprout legumes to reduce phytates and improve mineral absorption.",
            "Eat slowly and mindfully — reduces caloric intake by up to 15%.",
        ]
        return {
            "condition_strategies": strategies,
            "deficiency_alerts": deficiency_alerts,
            "top_health_tips": tips,
            "medical_disclaimer": (
                "Always consult a registered dietitian or physician before making "
                "significant dietary changes, especially with an existing medical condition."
            ),
        }


# ---------------------------------------------------------------------------
# Agent 4 — Food Log Agent
# ---------------------------------------------------------------------------

class FoodLogAgent(BaseAgent):
    """
    Orchestrates the full daily food log:
      1. Calls NutritionKnowledgeAgent for each meal.
      2. Aggregates daily totals.
      3. Compares against TDEE and macro targets.
      4. Calls HealthAdvisoryAgent with estimated micronutrient coverage.
      5. Calls DietRecommendationAgent for tomorrow's plan.
      6. Returns a consolidated analysis report.
    """
    name = "FoodLogAgent"

    def __init__(self, client: WatsonxClient) -> None:
        super().__init__(client)
        self.knowledge_agent     = NutritionKnowledgeAgent(client)
        self.diet_agent          = DietRecommendationAgent(client)
        self.health_agent        = HealthAdvisoryAgent(client)

    def run(self, profile: UserProfile, daily_log: DailyLog) -> Dict[str, Any]:
        console.print(f"\n[bold blue]═══ FoodLogAgent — processing {len(daily_log.meals)} meals ═══[/bold blue]")

        # ── Step 1: analyse each meal ──────────────────────────────────────
        meal_analyses: List[Dict[str, Any]] = []
        agg = {"calories_kcal": 0.0, "protein_g": 0.0, "carbs_g": 0.0,
               "fat_g": 0.0, "fiber_g": 0.0}

        for meal in daily_log.meals:
            console.print(f"  [cyan]→ NutritionKnowledgeAgent:[/cyan] analysing {meal.meal_type}…")
            analysis = self.knowledge_agent.run(meal)
            meal_analyses.append({"meal_type": meal.meal_type, "analysis": analysis})
            for key in agg:
                agg[key] = round(agg[key] + analysis.get("totals", {}).get(key, 0), 1)

        # ── Step 2: calorie gap ────────────────────────────────────────────
        target_kcal  = profile.tdee
        actual_kcal  = agg["calories_kcal"]
        calorie_gap  = round(actual_kcal - target_kcal, 1)
        macro_targets = {
            "protein_g":  round(target_kcal * 0.25 / 4),
            "carbs_g":    round(target_kcal * 0.50 / 4),
            "fat_g":      round(target_kcal * 0.25 / 9),
            "fiber_g":    28,
        }

        # ── Step 3: rough micronutrient estimate for advisory ──────────────
        #    (1 meal log ≈ 3 servings average coverage; simplified heuristic)
        num_meals = len(daily_log.meals)
        micro_estimate: Dict[str, float] = {
            "Iron":        round(num_meals * 3.5, 1),
            "Vitamin D":   round(num_meals * 80,  1),
            "Calcium":     round(num_meals * 170,  1),
            "Vitamin C":   round(num_meals * 28,   1),
            "Vitamin B12": round(num_meals * 0.5,  2),
            "Magnesium":   round(num_meals * 72,   1),
            "Folate":      round(num_meals * 107,  1),
            "Zinc":        round(num_meals * 1.6,  1),
            "Omega-3":     round(num_meals * 0.28, 2),
            "Potassium":   round(num_meals * 612,  1),
        }

        # ── Step 4: health advisory ────────────────────────────────────────
        console.print("  [cyan]→ HealthAdvisoryAgent:[/cyan] generating preventive strategies…")
        advisory = self.health_agent.run(profile, micro_estimate)

        # ── Step 5: diet recommendation ────────────────────────────────────
        console.print("  [cyan]→ DietRecommendationAgent:[/cyan] building personalised meal plan…")
        recommendation = self.diet_agent.run(profile)

        return {
            "user":              profile.name,
            "date":              daily_log.date,
            "bmi":               profile.bmi,
            "bmi_category":      profile.bmi_category,
            "calorie_target":    target_kcal,
            "calorie_actual":    actual_kcal,
            "calorie_gap":       calorie_gap,
            "calorie_status":    (
                "on_target"  if abs(calorie_gap) <= 100 else
                "over_target" if calorie_gap > 100 else "under_target"
            ),
            "macro_actual":      agg,
            "macro_targets":     macro_targets,
            "meal_analyses":     meal_analyses,
            "micronutrient_estimate": micro_estimate,
            "health_advisory":   advisory,
            "meal_recommendation": recommendation,
        }


# ---------------------------------------------------------------------------
# Rich display helpers
# ---------------------------------------------------------------------------

def display_report(report: Dict[str, Any]) -> None:
    """Pretty-print the consolidated analysis report to the terminal."""

    console.print()
    console.rule(f"[bold]NutriAI Report — {report['user']} · {report['date']}[/bold]")

    # ── 1. Calorie summary ─────────────────────────────────────────────────
    status_colour = {"on_target": "green", "over_target": "red", "under_target": "yellow"}
    sc = status_colour.get(report["calorie_status"], "white")
    console.print(Panel(
        f"BMI: [bold]{report['bmi']}[/bold] ({report['bmi_category']})\n"
        f"Calorie Target : [bold]{report['calorie_target']} kcal[/bold]\n"
        f"Calorie Actual : [bold]{report['calorie_actual']} kcal[/bold]\n"
        f"Calorie Gap    : [{sc}]{report['calorie_gap']:+.0f} kcal[/{sc}]  "
        f"[{sc}]({report['calorie_status'].replace('_', ' ')})[/{sc}]",
        title="[bold blue]Calorie Analysis[/bold blue]",
        border_style="blue",
    ))

    # ── 2. Macro comparison ────────────────────────────────────────────────
    macro_table = Table(box=box.SIMPLE_HEAD, show_header=True, header_style="bold")
    macro_table.add_column("Macronutrient")
    macro_table.add_column("Actual", justify="right")
    macro_table.add_column("Target", justify="right")
    macro_table.add_column("Δ",     justify="right")

    for key, label in [("protein_g","Protein (g)"), ("carbs_g","Carbs (g)"),
                        ("fat_g","Fat (g)"), ("fiber_g","Fiber (g)")]:
        actual = report["macro_actual"].get(key, 0)
        target = report["macro_targets"].get(key, 0)
        delta  = round(actual - target, 1)
        colour = "green" if abs(delta) <= target * 0.10 else ("red" if delta > 0 else "yellow")
        macro_table.add_row(label, str(actual), str(target), f"[{colour}]{delta:+}[/{colour}]")

    console.print(Panel(macro_table, title="[bold blue]Macro Comparison[/bold blue]", border_style="blue"))

    # ── 3. Meal breakdown ─────────────────────────────────────────────────
    for entry in report["meal_analyses"]:
        meal_type = entry["meal_type"]
        analysis  = entry["analysis"]
        totals    = analysis.get("totals", {})
        notes     = analysis.get("nutrition_notes", "")

        items_text = ""
        for item in analysis.get("items", []):
            items_text += (
                f"  • {item.get('quantity','')} {item.get('name','')}: "
                f"{item.get('calories_kcal',0)} kcal | "
                f"P:{item.get('protein_g',0)}g  C:{item.get('carbs_g',0)}g  "
                f"F:{item.get('fat_g',0)}g\n"
            )
        items_text += (
            f"\n  [bold]Total:[/bold] {totals.get('calories_kcal',0)} kcal · "
            f"P:{totals.get('protein_g',0)}g · C:{totals.get('carbs_g',0)}g · "
            f"Fat:{totals.get('fat_g',0)}g · Fiber:{totals.get('fiber_g',0)}g\n"
        )
        if notes:
            items_text += f"\n  [italic dim]{notes}[/italic dim]"

        console.print(Panel(items_text.strip(),
                            title=f"[bold cyan]{meal_type}[/bold cyan]",
                            border_style="cyan"))

    # ── 4. Micronutrient status ────────────────────────────────────────────
    micro_table = Table(box=box.SIMPLE_HEAD, show_header=True, header_style="bold")
    micro_table.add_column("Nutrient")
    micro_table.add_column("Est. Intake")
    micro_table.add_column("RDA Coverage")
    micro_table.add_column("Status")

    rda_ref = HealthAdvisoryAgent.RDA
    for nutrient, intake in report["micronutrient_estimate"].items():
        ref      = rda_ref.get(nutrient, {})
        rda_val  = ref.get("rda", 1)
        unit     = ref.get("unit", "")
        pct      = round(intake / rda_val * 100, 1)
        if pct >= 95:
            status_str, colour = "Optimal",      "green"
        elif pct >= 80:
            status_str, colour = "Near Target",  "cyan"
        elif pct >= 60:
            status_str, colour = "Low — Boost",  "yellow"
        else:
            status_str, colour = "Deficient",    "red"
        micro_table.add_row(
            nutrient,
            f"{intake} {unit}",
            f"{pct}%",
            f"[{colour}]{status_str}[/{colour}]",
        )

    console.print(Panel(micro_table,
                        title="[bold blue]Micronutrient Estimate vs. RDA[/bold blue]",
                        border_style="blue"))

    # ── 5. Deficiency alerts ───────────────────────────────────────────────
    alerts = report["health_advisory"].get("deficiency_alerts", [])
    if alerts:
        alert_text = ""
        for a in alerts:
            sev    = a.get("severity", "optimal")
            colour = {"deficient": "red", "low": "yellow",
                      "near_target": "cyan", "optimal": "green"}.get(sev, "white")
            alert_text += (
                f"[{colour}][{sev.upper()}][/{colour}] "
                f"[bold]{a['nutrient']}[/bold] ({a['rda_coverage_pct']}% RDA): "
                f"{a['correction']}\n"
            )
        console.print(Panel(alert_text.strip(),
                            title="[bold yellow]Deficiency Alerts[/bold yellow]",
                            border_style="yellow"))

    # ── 6. Condition strategies ────────────────────────────────────────────
    strategies = report["health_advisory"].get("condition_strategies", [])
    if strategies:
        strat_text = ""
        for s in strategies:
            strat_text += (
                f"[bold]{s['condition']}[/bold] — {s['key_focus']}\n"
                f"  ✓ Eat: {', '.join(s['recommended_foods'])}\n"
                f"  ✗ Limit: {', '.join(s['foods_to_limit'])}\n"
                f"  [italic]{s.get('evidence_tip','')}[/italic]\n\n"
            )
        console.print(Panel(strat_text.strip(),
                            title="[bold magenta]Preventive Health Strategies[/bold magenta]",
                            border_style="magenta"))

    # ── 7. Health tips ─────────────────────────────────────────────────────
    tips = report["health_advisory"].get("top_health_tips", [])
    if tips:
        tips_text = "\n".join(f"  {i+1}. {t}" for i, t in enumerate(tips))
        console.print(Panel(tips_text, title="[bold green]Top Actionable Tips[/bold green]",
                            border_style="green"))

    # ── 8. Tomorrow's meal plan ────────────────────────────────────────────
    meal_plan = report["meal_recommendation"].get("meal_plan", [])
    rationale = report["meal_recommendation"].get("plan_rationale", "")
    if meal_plan:
        plan_text = f"[italic dim]{rationale}[/italic dim]\n\n" if rationale else ""
        for m in meal_plan:
            plan_text += (
                f"[bold]{m['meal_type']}[/bold] ({m.get('time_suggestion','')}) "
                f"— ~{m.get('estimated_kcal',0)} kcal\n"
            )
            for food in m.get("items", []):
                plan_text += f"  • {food}\n"
            nh = m.get("nutrition_highlight", "")
            if nh:
                plan_text += f"  [dim]{nh}[/dim]\n"
            plan_text += "\n"
        console.print(Panel(plan_text.strip(),
                            title="[bold green]Recommended Meal Plan (Tomorrow)[/bold green]",
                            border_style="green"))

    # ── Disclaimer ─────────────────────────────────────────────────────────
    disclaimer = report["health_advisory"].get("medical_disclaimer", "")
    if disclaimer:
        console.print(Panel(f"[dim]{disclaimer}[/dim]",
                            title="Medical Disclaimer", border_style="dim"))

    console.print()


# ---------------------------------------------------------------------------
# Demo / interactive runner
# ---------------------------------------------------------------------------

def run_demo() -> None:
    """Run a fully worked example with a sample profile and meal log."""
    console.print(Panel.fit(
        "[bold blue]NutriAI[/bold blue] — Multi-Agent Nutrition Application\n"
        "[dim]Powered by IBM watsonx.ai[/dim]",
        border_style="blue",
    ))

    # ── Initialise watsonx client ──────────────────────────────────────────
    client = WatsonxClient()

    # ── Sample user profile ────────────────────────────────────────────────
    profile = UserProfile(
        name="Sarah",
        age=34,
        gender="female",
        weight_kg=72.0,
        height_cm=165.0,
        activity_level="moderately_active",
        goal="weight_loss",
        health_conditions=["pre-diabetes", "anemia"],
        allergies=["lactose"],
        diet_preference="flexitarian",
    )

    # ── Sample daily meal log ──────────────────────────────────────────────
    daily_log = DailyLog(
        date="2025-01-15",
        meals=[
            Meal(
                meal_type="Breakfast",
                time="7:00 AM",
                items=[
                    MealItem(name="Rolled oats",   quantity="60g"),
                    MealItem(name="Almond milk",   quantity="200ml"),
                    MealItem(name="Chia seeds",    quantity="1 tablespoon"),
                    MealItem(name="Mixed berries", quantity="80g"),
                    MealItem(name="Boiled egg",    quantity="1 large"),
                ],
            ),
            Meal(
                meal_type="Lunch",
                time="1:00 PM",
                items=[
                    MealItem(name="Lentil and spinach soup", quantity="1.5 cups"),
                    MealItem(name="Whole wheat pita",        quantity="1 medium"),
                    MealItem(name="Cucumber and tomato salad with olive oil", quantity="1 cup"),
                ],
            ),
            Meal(
                meal_type="Dinner",
                time="7:00 PM",
                items=[
                    MealItem(name="Grilled salmon fillet", quantity="120g"),
                    MealItem(name="Steamed broccoli",      quantity="1 cup"),
                    MealItem(name="Quinoa cooked",         quantity="150g"),
                ],
            ),
            Meal(
                meal_type="Snack",
                time="4:00 PM",
                items=[
                    MealItem(name="Mixed nuts (almonds and walnuts)", quantity="25g"),
                ],
            ),
        ],
    )

    # ── Orchestrate via FoodLogAgent ───────────────────────────────────────
    log_agent = FoodLogAgent(client)
    report    = log_agent.run(profile, daily_log)

    # ── Display results ────────────────────────────────────────────────────
    display_report(report)


def run_interactive() -> None:
    """Prompt the user to enter their own profile and meal details."""
    console.print(Panel.fit(
        "[bold blue]NutriAI[/bold blue] — Interactive Mode\n"
        "[dim]Enter your profile and today's meals for a personalised analysis.[/dim]",
        border_style="blue",
    ))

    client = WatsonxClient()

    # ── Profile ────────────────────────────────────────────────────────────
    console.print("\n[bold]── User Profile ──[/bold]")
    name       = console.input("  Name: ").strip() or "User"
    age        = int(console.input("  Age (years): ").strip())
    gender     = console.input("  Gender (male/female/other): ").strip().lower()
    weight_kg  = float(console.input("  Weight (kg): ").strip())
    height_cm  = float(console.input("  Height (cm): ").strip())
    activity   = console.input("  Activity level [sedentary/lightly_active/moderately_active/very_active]: ").strip() or "moderately_active"
    goal       = console.input("  Goal [weight_loss/maintenance/muscle_gain/medical_management]: ").strip() or "maintenance"
    conditions = [c.strip() for c in console.input("  Health conditions (comma-separated, or leave blank): ").split(",") if c.strip()]
    allergies  = [a.strip() for a in console.input("  Allergies (comma-separated, or leave blank): ").split(",") if a.strip()]
    diet_pref  = console.input("  Diet preference [omnivore/vegetarian/vegan/flexitarian/pescatarian]: ").strip() or "omnivore"

    profile = UserProfile(
        name=name, age=age, gender=gender, weight_kg=weight_kg,
        height_cm=height_cm, activity_level=activity, goal=goal,
        health_conditions=conditions, allergies=allergies,
        diet_preference=diet_pref,
    )

    # ── Meals ──────────────────────────────────────────────────────────────
    console.print("\n[bold]── Meal Log ──[/bold]")
    meals: List[Meal] = []
    meal_types = ["Breakfast", "Lunch", "Dinner", "Snack"]
    for mt in meal_types:
        add = console.input(f"  Log {mt}? (y/n): ").strip().lower()
        if add != "y":
            continue
        items: List[MealItem] = []
        console.print(f"  Enter items for {mt} (blank name to finish):")
        while True:
            food_name = console.input("    Food name: ").strip()
            if not food_name:
                break
            qty = console.input("    Quantity (e.g. 1 cup, 200g): ").strip() or "1 serving"
            items.append(MealItem(name=food_name, quantity=qty))
        if items:
            meals.append(Meal(meal_type=mt, items=items))

    if not meals:
        console.print("[yellow]No meals entered — running demo instead.[/yellow]")
        run_demo()
        return

    from datetime import date
    daily_log = DailyLog(date=str(date.today()), meals=meals)

    log_agent = FoodLogAgent(client)
    report    = log_agent.run(profile, daily_log)
    display_report(report)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        run_interactive()
    else:
        run_demo()
