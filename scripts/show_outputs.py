"""Print the text outputs of an executed notebook (stdout, tables, errors) - the numbers to quote."""
import sys, nbformat
nb = nbformat.read(sys.argv[1], 4)
for i, c in enumerate(nb.cells):
    if c.cell_type != "code": continue
    for o in c.get("outputs", []):
        if o.output_type == "stream": print(f"[{i}]", o.text[:1500])
        elif o.output_type in ("execute_result", "display_data") and "image/png" not in o.data and "text/plain" in o.data:
            print(f"[{i}]", o.data["text/plain"][:900])
        elif o.output_type == "error": print("ERROR", o.ename, o.evalue)
