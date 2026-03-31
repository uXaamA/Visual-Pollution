"""
UrbanEye Module 1 — VP Category Definitions & Prompt Templates
"""

VP_CATEGORIES = [
    "garbage",
    "litter",
    "broken_road",
    "dirty_road",
    "sewage",
    "construction",
    "broken_infra",
    "wires",
    "weeds",
    "banners",
    "graffiti",
]

VP_CATEGORY_IDX = {cat: i for i, cat in enumerate(VP_CATEGORIES)}
NUM_VP_CATEGORIES = len(VP_CATEGORIES)

VP_DESCRIPTIONS = {
    "garbage":      "Piles of garbage, waste bags, or uncollected refuse on streets or sidewalks",
    "litter":       "Scattered small debris, paper, plastic, or food waste on the ground",
    "broken_road":  "Potholes, cracks, damaged asphalt, or crumbling road surfaces",
    "dirty_road":   "Mud, oil stains, water puddles, or general dirtiness on road surfaces",
    "sewage":       "Open drains, sewage overflow, stagnant water, or raw sewage visible",
    "construction": "Active or abandoned construction sites, rubble, scaffolding, or building materials",
    "broken_infra": "Damaged walls, broken fences, collapsed structures, dilapidated buildings",
    "wires":        "Tangled overhead cables, exposed electrical wires, poorly managed utility lines",
    "weeds":        "Overgrown vegetation, weeds, or untrimmed plants in urban settings",
    "banners":      "Excessive signage, political banners, illegal billboards, or chaotic advertising",
    "graffiti":     "Vandalism graffiti, spray-painted tags, or defaced public surfaces",
}

SYSTEM_PROMPT = """You are an environmental quality analyst examining street-level photographs from South Asian cities.
Your task is to assess urban visual pollution — environmental degradation visible to the naked eye that negatively impacts quality of life.
Be objective, precise, and consistent in your assessments.
Always respond ONLY in valid JSON format, with no additional text or explanation outside the JSON."""

USER_PROMPT_TEMPLATE = """Analyze this street-level image for visual pollution indicators.

For each category below, assess:
1. present: true/false — is this type of pollution visible?
2. severity: 0.0–1.0 — how severe (0=absent, 0.3=mild, 0.6=moderate, 1.0=severe)
3. description: 1 sentence describing what you see (or "not present")

Categories to assess:
- garbage: {garbage}
- litter: {litter}
- broken_road: {broken_road}
- dirty_road: {dirty_road}
- sewage: {sewage}
- construction: {construction}
- broken_infra: {broken_infra}
- wires: {wires}
- weeds: {weeds}
- banners: {banners}
- graffiti: {graffiti}

Also provide:
- overall_vp_score: integer 1–10 (1=pristine, 10=severely polluted)
- reasoning: 1–2 sentences explaining your overall assessment

Respond ONLY in this exact JSON format:
{{
  "vp_categories": {{
    "garbage":      {{"present": false, "severity": 0.0, "description": "..."}},
    "litter":       {{"present": false, "severity": 0.0, "description": "..."}},
    "broken_road":  {{"present": false, "severity": 0.0, "description": "..."}},
    "dirty_road":   {{"present": false, "severity": 0.0, "description": "..."}},
    "sewage":       {{"present": false, "severity": 0.0, "description": "..."}},
    "construction": {{"present": false, "severity": 0.0, "description": "..."}},
    "broken_infra": {{"present": false, "severity": 0.0, "description": "..."}},
    "wires":        {{"present": false, "severity": 0.0, "description": "..."}},
    "weeds":        {{"present": false, "severity": 0.0, "description": "..."}},
    "banners":      {{"present": false, "severity": 0.0, "description": "..."}},
    "graffiti":     {{"present": false, "severity": 0.0, "description": "..."}}
  }},
  "overall_vp_score": 5,
  "reasoning": "..."
}}"""

def format_user_prompt() -> str:
    """Return the user prompt with category descriptions filled in."""
    return USER_PROMPT_TEMPLATE.format(**VP_DESCRIPTIONS)


ZEROSHOT_SIMPLE_PROMPT = """Look at this street image. Rate each visual pollution category on a scale of 0.0 to 1.0:

garbage (waste piles), litter (scattered debris), broken_road (potholes/cracks), 
dirty_road (mud/stains), sewage (open drains), construction (building sites/rubble), 
broken_infra (damaged structures), wires (tangled cables), weeds (overgrown plants), 
banners (excessive signage), graffiti (vandalism).

Give overall_vp_score from 1 (pristine) to 10 (severely polluted).

JSON only, no other text:
{"vp_categories": {"garbage": {"present": bool, "severity": float, "description": str}, ...all 11 categories...}, "overall_vp_score": int, "reasoning": str}"""