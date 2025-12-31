def build_translation_prompt(english_text):
    return f"""### Instruction:
Translate the following English software-related text into Dutch.

### English:
{english_text}

### Dutch:
"""
