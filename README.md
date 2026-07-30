# NutriAI — Multi-Agent Nutrition Application

> Evidence-based nutrition guidance powered by **IBM watsonx.ai** and a multi-agent architecture.

---

## Overview

NutriAI accepts a **user profile** (age, gender, weight, height, health conditions, allergies, diet preference) and a **daily meal log**, then orchestrates four specialised AI agents to produce:

| Output | Agent responsible |
|--------|------------------|
| Per-meal calorie & macro breakdown | NutritionKnowledgeAgent |
| Daily calorie gap vs. TDEE target | FoodLogAgent |
| Micronutrient estimate vs. RDA | FoodLogAgent + HealthAdvisoryAgent |
| Deficiency alerts & food corrections | HealthAdvisoryAgent |
| Condition-specific preventive strategies | HealthAdvisoryAgent |
| Personalised 1-day meal plan | DietRecommendationAgent |
| Top actionable health tips | HealthAdvisoryAgent |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                       FoodLogAgent                          │
│          (orchestrator — runs the full pipeline)            │
└───────┬──────────────────┬──────────────────┬──────────────┘
        │                  │                  │
        ▼                  ▼                  ▼
┌───────────────┐  ┌───────────────┐  ┌───────────────────┐
│  Nutrition    │  │     Diet      │  │      Health       │
│  Knowledge   │  │Recommendation │  │     Advisory      │
│    Agent      │  │    Agent      │  │      Agent        │
│               │  │               │  │                   │
│ Per-meal      │  │ Personalised  │  │ Preventive        │
│ calorie &     │  │ 1-day meal    │  │ strategies,       │
│ macro/micro   │  │ plan based    │  │ deficiency        │
│ estimates     │  │ on profile    │  │ alerts & tips     │
└───────────────┘  └───────────────┘  └───────────────────┘
        │                  │                  │
        └──────────────────┴──────────────────┘
                           │
               ┌───────────────────────┐
               │   IBM watsonx.ai LLM  │
               │  (Granite 3.3 8B or   │
               │   any deployed model) │
               └───────────────────────┘
```

Each agent sends a structured system + user prompt to the LLM and parses a typed JSON response.  
All agents include **fallback heuristic logic** so the app runs fully offline without watsonx.ai credentials.

---

## Agents

### 1. NutritionKnowledgeAgent
Analyses a single meal (list of food items + quantities) and returns:
- Per-item calories, protein, carbs, fat, fiber, key micronutrients
- Meal totals
- Evidence-based nutrition note

### 2. DietRecommendationAgent
Takes the user profile (including TDEE target, health conditions, allergies, diet preference) and produces:
- A structured 5-meal 1-day plan (Breakfast, Snack, Lunch, Snack, Dinner)
- Estimated calories per meal
- Nutrition highlights and overall plan rationale

### 3. HealthAdvisoryAgent
Given the user's conditions and estimated micronutrient intake vs. RDA:
- Generates condition-specific dietary strategies (pre-diabetes, anemia, hypertension, obesity, etc.)
- Flags deficiency alerts with severity (optimal / near target / low / deficient)
- Provides food-based correction recommendations
- Lists top actionable daily health tips

### 4. FoodLogAgent *(orchestrator)*
- Iterates over the daily meal log, calling `NutritionKnowledgeAgent` for each meal
- Aggregates daily totals and computes calorie gap vs. TDEE
- Builds a micronutrient intake estimate and calls `HealthAdvisoryAgent`
- Calls `DietRecommendationAgent` for a personalised tomorrow plan
- Returns a single consolidated report dict passed to the rich terminal renderer

---

## Setup

### Prerequisites
- Python 3.10+
- An [IBM watsonx.ai](https://www.ibm.com/products/watsonx-ai) account with a deployed foundation model  
  *(optional — the app runs in fallback mode without credentials)*

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure watsonx.ai (optional)

Create a `.env` file in the project root:

```dotenv
WATSONX_URL=https://us-south.ml.cloud.ibm.com
WATSONX_APIKEY=your_ibm_cloud_api_key
WATSONX_PROJECT_ID=your_watsonx_project_id
WATSONX_MODEL_ID=ibm/granite-3-3-8b-instruct
```

> If these variables are not set, NutriAI automatically falls back to built-in heuristic responses — no error, just a warning banner.

---

## Usage

### Demo mode (pre-built sample profile + meal log)

```bash
python app.py
```

Runs a fully worked example for **Sarah, 34F, flexitarian, pre-diabetic + anemia**, with a breakfast / lunch / dinner / snack log.

### Interactive mode (enter your own data)

```bash
python app.py --interactive
```

Prompts you step-by-step for:
1. Your profile (name, age, gender, weight, height, activity, goal, conditions, allergies, diet)
2. Each meal of the day (food name + quantity per item)

---

## Sample Output

```
╭────────────────────────────────────────╮
│  NutriAI — Multi-Agent Nutrition App   │
│  Powered by IBM watsonx.ai             │
╰────────────────────────────────────────╯

═══ FoodLogAgent — processing 4 meals ═══
  → NutritionKnowledgeAgent: analysing Breakfast…
  → NutritionKnowledgeAgent: analysing Lunch…
  → NutritionKnowledgeAgent: analysing Dinner…
  → NutritionKnowledgeAgent: analysing Snack…
  → HealthAdvisoryAgent: generating preventive strategies…
  → DietRecommendationAgent: building personalised meal plan…

────────── NutriAI Report — Sarah · 2025-01-15 ──────────

╭─ Calorie Analysis ────────────────────────────────────╮
│ BMI: 26.4 (Overweight)                                │
│ Calorie Target : 1720 kcal                            │
│ Calorie Actual : 1650 kcal                            │
│ Calorie Gap    : -70 kcal  (on target)                │
╰───────────────────────────────────────────────────────╯

╭─ Macro Comparison ────────────────────────────────────╮
│ Macronutrient  Actual  Target   Δ                     │
│ Protein (g)      102     107   -5                     │
│ Carbs (g)        195     215  -20                     │
│ Fat (g)           46      48   -2                     │
│ Fiber (g)         24      28   -4                     │
╰───────────────────────────────────────────────────────╯

... (meal breakdowns, micronutrient table, deficiency alerts,
     condition strategies, tips, tomorrow's meal plan)
```

---

## Data Models

| Model | Fields |
|-------|--------|
| `UserProfile` | name, age, gender, weight_kg, height_cm, activity_level, goal, health_conditions, allergies, diet_preference |
| `MealItem` | name, quantity |
| `Meal` | meal_type, items, time |
| `DailyLog` | date, meals |

Computed properties on `UserProfile`:
- `.bmi` — Body Mass Index
- `.bmi_category` — Underweight / Normal / Overweight / Obese
- `.tdee` — Total Daily Energy Expenditure (Mifflin-St Jeor + activity + goal adjustment)

---

## Project Structure

```
nutrition-agent/
├── app.py              # Main application — all agents and CLI runner
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── .env                # (create yourself) watsonx.ai credentials
```

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `ibm-watsonx-ai` | IBM watsonx.ai foundation model inference |
| `python-dotenv` | Load `.env` credentials |
| `pydantic` | Typed data models with validation |
| `rich` | Beautiful terminal output (tables, panels, colours) |
| `typer` | CLI framework (available for extension) |

---

## Extending NutriAI

- **Add a new agent**: subclass `BaseAgent`, implement `run()`, wire it into `FoodLogAgent`
- **Swap the model**: change `WATSONX_MODEL_ID` in `.env` to any model deployed in your watsonx.ai project
- **Add a REST API**: wrap `FoodLogAgent.run()` in a FastAPI endpoint — the report dict is already JSON-serialisable
- **Persist logs**: save `DailyLog` objects to a database (SQLite, PostgreSQL) for trend analysis over time
- **Export to HTML**: pass the report dict to a Jinja2 template similar to the included `nutriai-expert-nutrition-agent.html`

---

## Disclaimer

NutriAI provides general nutrition education and evidence-based guidance only.  
It is **not** a substitute for professional medical or dietary advice.  
Always consult a registered dietitian, nutritionist, or physician before making significant changes to your diet — especially with an existing medical condition.

---

*Made with IBM Bob*
