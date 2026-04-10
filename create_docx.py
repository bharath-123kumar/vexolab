from docx import Document

def create_report():
    doc = Document()
    doc.add_heading('Vexoo Labs - AI Engineer Assignment', 0)

    doc.add_heading('Ingestion + Pyramid Approach', level=1)
    p = doc.add_paragraph()
    p.add_run('2-Page Sliding Window: ').bold = True
    p.add_run('Implemented a character-based window logic (e.g., character constraints substituting page lengths) with defined overlapping offsets to maintain context between theoretical pages.')

    p2 = doc.add_paragraph()
    p2.add_run('Knowledge Pyramid: ').bold = True
    p2.add_run('Extracted four semantic layers per chunk:\n'
               '  1. Raw Text: The unprocessed window sliding block.\n'
               '  2. Chunk Summary: Extrapolated first-sentence extraction (simulating an LLM summarizing call).\n'
               '  3. Category Label: A lightweight rule-based thematic classifier.\n'
               '  4. Distilled Knowledge: Keyword extraction prioritized by length and uniqueness.')

    p3 = doc.add_paragraph()
    p3.add_run('Retrieval: ').bold = True
    p3.add_run('TF-IDF vectorization with Cosine Similarity enables vector space modeling, allowing query matching against any individual pyramid layer across all chunks simultaneously. A match returns the comprehensive view of its linked pyramid node hierarchy.')

    doc.add_heading('GSM8K Training Setup', level=1)
    p4 = doc.add_paragraph()
    p4.add_run('Dataset & Approach: ').bold = True
    p4.add_run('3000 training samples and 1000 test samples sourced from `openai/gsm8k`. The pipeline prepares prompt structures tailored for the causal generation formatting of `meta-llama/Llama-3.2-1B`.')

    p5 = doc.add_paragraph()
    p5.add_run('LoRA-Based SFT: ').bold = True
    p5.add_run('Low-Rank Adaptation is configured on attention projections (`q_proj`, `v_proj`, etc.). The script utilizes PEFT in conjunction with Huggingface’s SFTTrainer class to memory-efficiently fine-tune large language models utilizing 8-bit paged optimizers.')

    doc.add_heading('Key Design Decisions & Assumptions', level=1)
    doc.add_paragraph('- Avoiding Unnecessary Dependencies: Relied on simulated rule-based extractions for summaries and categories to create an easily executable, standalone Python script without demanding robust external API dependencies for evaluation.', style='List Bullet')
    doc.add_paragraph('- Flattened index for retrieval: Instead of traversing a layered tree, flattening queryable components into a singular matrix vastly speeds up searching. When a match occurs, the corresponding system extracts the full parent object seamlessly.', style='List Bullet')

    doc.add_heading('Bonus: Reasoning-Aware Component Architecture', level=1)
    doc.add_paragraph('To design a plug-and-play reasoning engine framework, I architected a "Router-Adapter mechanism":')
    doc.add_paragraph('1. Embedding & Classification (The Router Layer): The incoming user prompt is embedded using a small encoding model mapping. A lightweight gating classification layer evaluates this vector to act as the traffic router identifying the domain of the input (e.g., Math, General QA, Code, Legal).', style='List Number')
    doc.add_paragraph('2. Specialized Adapters (The Engine): The router triggers specific active LoRA adapters tailored for that reasoning (a math LoRA subset logic vs. legal subset context logic). This allows the base foundation model to dynamically load optimized weights relevant per query seamlessly in memory without swapping bases.', style='List Number')
    doc.add_paragraph('3. Fallback Route: Ambiguous queries that fail threshold probabilities fall back onto the baseline standard generic instructions mechanism.', style='List Number')

    doc.save('report.docx')
    print("report.docx created successfully!")

if __name__ == '__main__':
    create_report()
