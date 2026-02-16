#!/bin/bash
# Analyze evaluation results and compare with paper

set -e

RESULTS_FILE="${1:-schemabench/results/llama3_2_3b_srl_schema.jsonl}"

if [ ! -f "$RESULTS_FILE" ]; then
    echo "Error: Results file not found: $RESULTS_FILE"
    exit 1
fi

echo "=========================================="
echo "Analyzing results from: $RESULTS_FILE"
echo "=========================================="
echo ""

# Overall accuracy
echo "=== Overall Accuracy ==="
cat "$RESULTS_FILE" | jq -s 'map(.score) | add / length * 100' | xargs printf "Overall: %.2f%%\n"
echo ""

# Per-benchmark accuracy
echo "=== Per-Benchmark Accuracy ==="
for bench in "COMPLEX" "CUSTOM" "ESCAPE"; do
    echo -n "$bench: "
    cat "$RESULTS_FILE" | jq -s --arg bench "$bench" \
        'map(select(.dataset | startswith($bench))) |
         if length > 0 then (map(.score) | add / length * 100) else 0 end' | \
        xargs printf "%.2f%%\n"
done
echo ""

# Paper comparison
echo "=== Comparison with Paper (Table results) ==="
echo "Benchmark       Our Result    Paper Result    Difference"
echo "--------------------------------------------------------"
printf "Complex         "
cat "$RESULTS_FILE" | jq -s 'map(select(.dataset | startswith("COMPLEX"))) |
     if length > 0 then (map(.score) | add / length * 100) else 0 end' | \
     xargs printf "%.2f%%         82.25%%         "
cat "$RESULTS_FILE" | jq -s 'map(select(.dataset | startswith("COMPLEX"))) |
     if length > 0 then (map(.score) | add / length * 100 - 82.25) else 0 end' | \
     xargs printf "%.2f%%\n"

printf "Custom          "
cat "$RESULTS_FILE" | jq -s 'map(select(.dataset | startswith("CUSTOM"))) |
     if length > 0 then (map(.score) | add / length * 100) else 0 end' | \
     xargs printf "%.2f%%         66.13%%         "
cat "$RESULTS_FILE" | jq -s 'map(select(.dataset | startswith("CUSTOM"))) |
     if length > 0 then (map(.score) | add / length * 100 - 66.13) else 0 end' | \
     xargs printf "%.2f%%\n"

printf "Escape          "
cat "$RESULTS_FILE" | jq -s 'map(select(.dataset | startswith("ESCAPE"))) |
     if length > 0 then (map(.score) | add / length * 100) else 0 end' | \
     xargs printf "%.2f%%         69.10%%         "
cat "$RESULTS_FILE" | jq -s 'map(select(.dataset | startswith("ESCAPE"))) |
     if length > 0 then (map(.score) | add / length * 100 - 69.10) else 0 end' | \
     xargs printf "%.2f%%\n"

printf "Overall         "
cat "$RESULTS_FILE" | jq -s 'map(.score) | add / length * 100' | \
     xargs printf "%.2f%%         72.50%%         "
cat "$RESULTS_FILE" | jq -s 'map(.score) | add / length * 100 - 72.50' | \
     xargs printf "%.2f%%\n"
echo ""

# Error statistics
echo "=== Error Statistics ==="
echo "Total test cases: $(cat "$RESULTS_FILE" | jq -s 'length')"
echo "Passed: $(cat "$RESULTS_FILE" | jq -s 'map(select(.score == true)) | length')"
echo "Failed: $(cat "$RESULTS_FILE" | jq -s 'map(select(.score == false)) | length')"
echo ""

echo "Error types:"
cat "$RESULTS_FILE" | jq -s 'map(select(.error != null) | .error.type) |
     group_by(.) |
     map({type: .[0], count: length}) |
     sort_by(-.count)' | jq -r '.[] | "  \(.type): \(.count)"'
echo ""

echo "=========================================="
echo "Analysis complete!"
echo "=========================================="
