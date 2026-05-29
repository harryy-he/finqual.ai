import re
import numpy as np
import pandas as pd


def build_rule(equation_str: str, prefer_balance: list[str] = None) -> dict:
    lhs, rhs = equation_str.split("=")
    lhs = lhs.strip()
    rhs = rhs.strip()

    def normalize(text: str) -> str:
        return text.replace(" ", "_").lower().strip()

    # Cleanly isolate distinct metric names across the entire equation string
    raw_variables = re.findall(r"[A-Za-z][A-Za-z\s,\-\(\)\']*", equation_str)
    variables = sorted(
        list({v.strip() for v in raw_variables if v.strip()}),
        key=len,
        reverse=True,
    )

    if prefer_balance is None:
        prefer_balance = []

    def calc(**kwargs):
        # Normalize incoming key valuations
        known_vars = {
            normalize(k): v for k, v in kwargs.items() if v is not None
        }
        missing = [normalize(k) for k, v in kwargs.items() if v is None]

        if len(missing) != 1:
            return None
        missing_key = missing[0]

        # --- FIX: Split elements by explicit operator boundaries safely ---
        # Find all operators (+ or -) and terms on the RHS
        # Ensure the first term defaults to positive if no sign is present
        rhs_tokens = re.findall(r"([+-]?)\s*([^+-]+)", rhs)

        var_signs = {}
        for sign, term in rhs_tokens:
            term_clean = term.strip()
            if term_clean:
                # Map the structural sign (-1 for explicit negative, else 1)
                sign_val = -1 if sign == "-" else 1
                var_signs[normalize(term_clean)] = sign_val

        lhs_key = normalize(lhs)

        # Case A: Solving for LHS (Target Metric)
        if missing_key == lhs_key:
            total = 0.0
            for var, sign_val in var_signs.items():
                if var not in known_vars:
                    return None
                total += sign_val * known_vars[var]
            return total

        # Case B: Solving for a missing RHS sub-component
        if missing_key not in var_signs:
            return None  # Variable is not part of this rule equation

        missing_sign = var_signs[missing_key]
        lhs_val = known_vars.get(lhs_key)
        if lhs_val is None:
            return None

        other_sum = 0.0
        for var, sign_val in var_signs.items():
            if var != missing_key:
                if var not in known_vars:
                    return None
                other_sum += sign_val * known_vars[var]

        # Standard linear isolation math: missing_var = (lhs - sum_of_others) / sign
        return (lhs_val - other_sum) / missing_sign

    return {
        "name": equation_str,
        "vars": variables,
        "calc": calc,
        "prefer_balance": [normalize(v) for v in prefer_balance],
    }


class ProbabilisticRuleEngine:

    def __init__(self, rules: list[dict], confidence_threshold: float = 0.20):
        self.rules = rules
        self.confidence_threshold = confidence_threshold

    def _normalize(self, text: str) -> str:
        return text.replace(" ", "_").lower().strip()

    def balance_period(
        self, period_values: pd.Series, period_confidences: pd.Series
    ) -> pd.Series:
        data = period_values.to_dict()
        confidences = period_confidences.to_dict()

        for rule in self.rules:
            # Gather exact parameter matches directly out of series vector data maps
            calc_kwargs = {var: data.get(var, 0.0) for var in rule["vars"]}

            lhs_name = rule["name"].split("=")[0].strip()

            test_kwargs = calc_kwargs.copy()
            test_kwargs[lhs_name] = None
            calculated_lhs = rule["calc"](**test_kwargs)

            actual_lhs = data.get(lhs_name, 0.0)

            # If equation breaks balancing constraints
            if calculated_lhs is not None and not np.isclose(
                actual_lhs, calculated_lhs, atol=1e-2
            ):
                chosen_variable = None

                # 1. Apply user balancing target configurations if defined
                if rule["prefer_balance"]:
                    for preferred_norm in rule["prefer_balance"]:
                        for var in rule["vars"]:
                            if self._normalize(var) == preferred_norm:
                                chosen_variable = var
                                break
                        if chosen_variable:
                            break

                # 2. Fallback: Adjust the variable with the lowest confidence score
                if not chosen_variable:
                    chosen_variable = min(
                        rule["vars"], key=lambda v: confidences.get(v, 0.0)
                    )

                # Execute mathematical plug balancing correction loop
                solve_kwargs = calc_kwargs.copy()
                solve_kwargs[chosen_variable] = None

                plug_value = rule["calc"](**solve_kwargs)

                if plug_value is not None:
                    data[chosen_variable] = float(plug_value)

        return pd.Series(data)

    def process(self, df_raw: pd.DataFrame, metrics: list) -> pd.DataFrame:
        df = df_raw.copy()

        # Low confidence data floor cleaning rule
        df.loc[df["total_confidence"] < self.confidence_threshold, "val"] = 0.0

        # Output template generation pivot tables
        val_pivot = df.pivot_table(
            index="yf", columns="end", values="val", aggfunc="first"
        ).reindex(metrics, fill_value=0.0)

        conf_pivot = df.pivot_table(
            index="yf", columns="end", values="total_confidence", aggfunc="first"
        ).reindex(metrics, fill_value=0.0)

        balanced_columns = {}
        for col in val_pivot.columns:
            balanced_columns[col] = self.balance_period(
                val_pivot[col], conf_pivot[col]
            )

        balanced_df = pd.DataFrame(balanced_columns)
        return balanced_df.reindex(metrics).sort_index(axis=1)