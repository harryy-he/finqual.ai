import re
import numpy as np
import pandas as pd


def build_rule(equation_str: str, prefer_balance: list[str] = None) -> dict:
    lhs, rhs = equation_str.split("=")
    lhs = lhs.strip()
    rhs = rhs.strip()

    def normalize(text: str) -> str:
        return text.replace(" ", "_").lower().strip()

    # --- THE FIX: Isolate word components, explicitly ignoring math operators ---
    # This finds clean blocks of letters/spaces and completely stops at - or +
    raw_variables = re.findall(r"[A-Za-z][A-Za-z\s,\(\)\']*", equation_str)

    # Strip whitespace and filter out empty strings or single trailing characters
    variables = sorted(
        list({v.strip() for v in raw_variables if v.strip()}),
        key=len,
        reverse=True,
    )

    if prefer_balance is None:
        prefer_balance = []

    def calc(**kwargs):
        known_vars = {
            normalize(k): v for k, v in kwargs.items() if v is not None
        }
        missing = [normalize(k) for k, v in kwargs.items() if v is None]

        if len(missing) != 1:
            return None
        missing_key = missing[0]

        # Tokenize RHS by explicit operator boundaries safely
        rhs_tokens = re.findall(r"([+-]?)\s*([^+-]+)", rhs)

        var_signs = {}
        for sign, term in rhs_tokens:
            term_clean = term.strip()
            if term_clean:
                sign_val = -1 if sign == "-" else 1
                var_signs[normalize(term_clean)] = sign_val

        lhs_key = normalize(lhs)

        # Case A: Solving for LHS
        if missing_key == lhs_key:
            total = 0.0
            for var, sign_val in var_signs.items():
                if var not in known_vars or pd.isna(known_vars[var]):
                    return None
                total += sign_val * known_vars[var]
            return total

        # Case B: Solving for RHS sub-component
        if missing_key not in var_signs:
            return None

        missing_sign = var_signs[missing_key]
        lhs_val = known_vars.get(lhs_key)
        if lhs_val is None or pd.isna(lhs_val):
            return None

        other_sum = 0.0
        for var, sign_val in var_signs.items():
            if var != missing_key:
                if var not in known_vars or pd.isna(known_vars[var]):
                    return None
                other_sum += sign_val * known_vars[var]

        return (lhs_val - other_sum) / missing_sign

    return {
        "name": equation_str,
        "lhs": lhs,
        "vars": variables,
        "calc": calc,
        "prefer_balance": [normalize(v) for v in prefer_balance],
    }


class ProbabilisticRuleEngine:

    def __init__(self, rules: list[dict], confidence_threshold: float = 0.20):
        self.rules = rules
        self.confidence_threshold = confidence_threshold
        self.notes = []  # Tracks adjustments systematically across processing runs

    def _normalize(self, text: str) -> str:
        return text.replace(" ", "_").lower().strip()

    def balance_period(
            self,
            period_col: str,
            period_values: pd.Series,
            period_confidences: pd.Series,
    ) -> tuple[pd.Series, pd.Series]:
        """Balances a single financial column profile using probabilistic confidence scores

        and targeted fallback rules.
        """
        data = period_values.to_dict()
        confidences = period_confidences.to_dict()
        updated_vars = set()

        for rule in self.rules:
            lhs_name = rule["lhs"]
            all_vars = list(set(rule["vars"] + [lhs_name]))

            # Gather present parameter matrices matching the rules definition
            calc_kwargs = {var: data.get(var, 0.0) if not pd.isna(data.get(var)) else None for var in all_vars}

            # Check for NaN values - if exactly one variable is NaN, solve for it
            nan_vars = [v for v in all_vars if calc_kwargs.get(v) is None]
            
            if len(nan_vars) == 1:
                # Exactly one variable is NaN - solve for it
                solve_var = nan_vars[0]
                solve_kwargs = calc_kwargs.copy()
                solve_kwargs[solve_var] = None
                
                plug_value = rule["calc"](**solve_kwargs)
                if plug_value is not None and not pd.isna(plug_value):
                    data[solve_var] = float(plug_value)
                    confidences[solve_var] = 1.0
                    updated_vars.add(solve_var)
                    self.notes.append(
                        f"Period '{period_col}': Filled '{solve_var}' "
                        f"using rule '{rule['name']}'"
                    )
                    continue

            # Check if current equation breaks balancing constraints
            test_kwargs = calc_kwargs.copy()
            test_kwargs[lhs_name] = None

            calculated_lhs = rule["calc"](**test_kwargs)
            actual_lhs = data.get(lhs_name, 0.0) if not pd.isna(data.get(lhs_name)) else None

            if calculated_lhs is not None and actual_lhs is not None and not np.isclose(
                    actual_lhs, calculated_lhs, atol=1e-2
            ):
                # Identify low-confidence line items that can be adjusted
                low_conf_vars = [
                    v
                    for v in all_vars
                    if confidences.get(v, 0.0) < 3.0
                       and v not in updated_vars
                ]

                if not low_conf_vars:
                    low_conf_vars = all_vars

                chosen_variable = None

                # --- FIX: Track the prior probability safely up front for logging ---
                min_prob = min(confidences.get(v, 0.0) for v in low_conf_vars)

                # 1. Prioritize user balancing configuration first across the low-confidence pool
                if rule["prefer_balance"]:
                    preferred_found = [
                        v
                        for v in low_conf_vars
                        if self._normalize(v) in rule["prefer_balance"]
                    ]
                    if preferred_found:
                        chosen_variable = preferred_found[0]
                        # Capture exact confidence of our preferred variable
                        min_prob = confidences.get(chosen_variable, 0.0)

                # 2. Fallback: Find absolute lowest confidence if no preferred target matches
                if not chosen_variable:
                    candidates = [
                        v
                        for v in low_conf_vars
                        if np.isclose(confidences.get(v, 0.0), min_prob)
                    ]

                    if candidates:
                        if len(candidates) == 1:
                            chosen_variable = candidates[0]
                        else:
                            chosen_variable = candidates[0]

                # Skip if no variable to adjust
                if not chosen_variable:
                    continue

                # Execute mathematical plug balancing correction loop
                solve_kwargs = calc_kwargs.copy()
                solve_kwargs[chosen_variable] = None

                plug_value = rule["calc"](**solve_kwargs)

                if plug_value is not None:
                    data[chosen_variable] = float(plug_value)
                    confidences[chosen_variable] = 1.0  # Lock confidence high
                    updated_vars.add(chosen_variable)

                    self.notes.append(
                        f"Period '{period_col}': Recalculated '{chosen_variable}' "
                        f"using rule '{rule['name']}' (Prior Prob: {min_prob:.2f})"
                    )

        return pd.Series(data), pd.Series(confidences)

    def process(
        self, df_raw: pd.DataFrame, metrics: list
    ) -> tuple[pd.DataFrame, list[str]]:
        """Processes the input DataFrame, runs the balancing algorithm, and returns

        the balanced data alongside tracking execution notes.
        """
        self.notes = []  # Clear historical notes from past execution runs
        df = df_raw.copy()

        # Low confidence data floor cleaning rule
        df.loc[df["total_confidence"] < self.confidence_threshold, "val"] = 0.0

        # ---

        # Generate output template pivot tables mapping raw metrics directly
        # Use 'max' to pick highest confidence value when duplicates exist
        val_pivot = df.pivot_table(
            index="yf", columns=["end", "filed"], values="val", aggfunc="max"
        ).reindex(metrics, fill_value=0.0)

        conf_pivot = df.pivot_table(
            index="yf",
            columns=["end", "filed"],
            values="total_confidence",
            aggfunc="max",
        ).reindex(metrics, fill_value=0.0)

        balanced_values = {}
        for col in val_pivot.columns:
            bal_vals, _ = self.balance_period(col, val_pivot[col], conf_pivot[col])
            balanced_values[col] = bal_vals

        balanced_df = pd.DataFrame(balanced_values)

        # Filter out columns where all values are 0 (no actual data for that period)
        non_zero_cols = balanced_df.columns[balanced_df.abs().sum() > 0]
        balanced_df = balanced_df[non_zero_cols]

        balanced_df = balanced_df.reindex(metrics).sort_index(axis=1)

        return balanced_df, self.notes