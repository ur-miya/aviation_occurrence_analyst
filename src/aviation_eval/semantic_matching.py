
from aviation_eval.evaluate import normalize_factor


def unique_factors(factors):

    result = []
    seen = set()

    for factor in factors:

        key = (
            factor.report_id,
            normalize_factor(factor.factor),
        )

        if key not in seen:
            seen.add(key)
            result.append(factor)

    return result


def maximum_matching(adjacency):

    matched_reference = {}

    def augment(predicted_index, visited):

        for reference_index in adjacency.get(
            predicted_index, []
        ):

            if reference_index in visited:
                continue

            visited.add(reference_index)

            previous = matched_reference.get(
                reference_index
            )

            if (
                previous is None
                or augment(previous, visited)
            ):

                matched_reference[
                    reference_index
                ] = predicted_index

                return True

        return False

    for predicted_index in adjacency:

        augment(
            predicted_index,
            set(),
        )

    return sorted([
        (predicted_index, reference_index)
        for reference_index, predicted_index
        in matched_reference.items()
    ])


def calculate_scores(tp, predicted_count, reference_count):

    fp = predicted_count - tp
    fn = reference_count - tp

    precision = (
        tp / predicted_count
        if predicted_count else 0.0
    )

    recall = (
        tp / reference_count
        if reference_count else 0.0
    )

    denominator = 2 * tp + fp + fn

    f1 = (
        2 * tp / denominator
        if denominator else None
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def semantic_factor_metrics(
    predicted,
    reference,
    cache,
):

    predicted = unique_factors(predicted)
    reference = unique_factors(reference)

    adjacency = {
        i: []
        for i in range(len(predicted))
    }

    possible_adjacency = {
        i: []
        for i in range(len(predicted))
    }

    judgments = []

    failed_pairs = 0

    for i, p in enumerate(predicted):

        for j, r in enumerate(reference):

            # Attribution must match.
            if p.report_id != r.report_id:
                continue

            exact = (
                normalize_factor(p.factor)
                == normalize_factor(r.factor)
            )

            if exact:

                equivalent = True
                rationale = "Exact normalized match."
                method = "exact"

            else:

                verdict = cache.semantic_match(
                    report_id=p.report_id,
                    reference_factor=r.factor,
                    predicted_factor=p.factor,
                )

                method = "llm"

                if verdict is None:

                    equivalent = None
                    rationale = None
                    failed_pairs += 1

                else:

                    equivalent = verdict.equivalent
                    rationale = verdict.rationale

            if equivalent is True:

                adjacency[i].append(j)
                possible_adjacency[i].append(j)

            elif equivalent is None:

                possible_adjacency[i].append(j)

            judgments.append({
                "report_id": p.report_id,
                "predicted_index": i,
                "reference_index": j,
                "predicted_factor": p.factor,
                "reference_factor": r.factor,
                "equivalent": equivalent,
                "rationale": rationale,
                "method": method,
            })

    matches = maximum_matching(adjacency)

    possible_matches = maximum_matching(
        possible_adjacency
    )

    lower = calculate_scores(
        len(matches),
        len(predicted),
        len(reference),
    )

    upper = calculate_scores(
        len(possible_matches),
        len(predicted),
        len(reference),
    )

    matched_factors = []

    for i, j in matches:

        matched_factors.append({
            "report_id": predicted[i].report_id,
            "predicted_factor": predicted[i].factor,
            "reference_factor": reference[j].factor,
        })

    complete = failed_pairs == 0

    return {
        "complete": complete,
        "failed_pairs": failed_pairs,
        "predicted_count": len(predicted),
        "reference_count": len(reference),
        "precision": (
            lower["precision"]
            if complete else None
        ),
        "recall": (
            lower["recall"]
            if complete else None
        ),
        "f1": (
            lower["f1"]
            if complete else None
        ),
        "f1_lower_bound": lower["f1"],
        "f1_upper_bound": upper["f1"],
        "tp": lower["tp"] if complete else None,
        "fp": lower["fp"] if complete else None,
        "fn": lower["fn"] if complete else None,
        "matches": matched_factors,
        "pair_judgments": judgments,
    }
