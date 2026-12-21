
def canonical_preference_pairs(records: list) -> dict:

    pairs = []

    for record in records:

        prompt_id = record["prompt_id"]

        # Sort candidates by ascending rank
        candidates = sorted(
            record["candidates"],
            key=lambda c: c["rank"]
        )

        n = len(candidates)

        # Generate all winner-loser combinations
        for i in range(n):
            for j in range(i + 1, n):

                pairs.append({
                    "prompt_id": prompt_id,
                    "winner_id": candidates[i]["id"],
                    "loser_id": candidates[j]["id"]
                })

    return {"pairs": pairs}
