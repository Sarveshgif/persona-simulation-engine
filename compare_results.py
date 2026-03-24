import json
from rich.console import Console
from rich.table import Table

console = Console()

def generate_comparison():
    try:
        with open("final_validation_output.json", "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        print("Wait for run_validation.py to finish first!")
        return

    # Organize data by Question ID
    matrix = {}
    personas = sorted(list(set(item['persona_id'] for item in data)))
    
    for item in data:
        q_id = item['question_id']
        p_id = item['persona_id']
        # Extract just the CHOICE part of the response
        choice = item['response'].split('\n')[0].replace('CHOICE:', '').strip()
        
        if q_id not in matrix:
            matrix[q_id] = {}
        matrix[q_id][p_id] = choice

    # Build the Table
    table = Table(title="Persona Decision Comparison")
    table.add_column("Q_ID", style="cyan")
    for p_id in personas:
        table.add_column(f"Persona: {p_id}", style="magenta")

    for q_id in sorted(matrix.keys()):
        row = [q_id]
        for p_id in personas:
            row.append(matrix[q_id].get(p_id, "N/A"))
        table.add_row(*row)

    console.print(table)

if __name__ == "__main__":
    generate_comparison()