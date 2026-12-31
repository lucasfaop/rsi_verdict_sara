"""Typed VERDICT formulas for the statutes supplied with SARA v1."""

from fractions import Fraction
import re

import rsi_compile
import rsi_policy


class UnsupportedHypothesis(ValueError):
    """The hypothesis cannot safely be routed to a SARA provision."""


def conjunction(*parts):
    return parts[0] if len(parts) == 1 else ["and", *parts]


def disjunction(*parts):
    return parts[0] if len(parts) == 1 else ["or", *parts]


def minimum(left, right):
    return ["ite", ["<=", left, right], left, right]


def maximum(left, right):
    return ["ite", [">=", left, right], left, right]


def dollars(value):
    number = Fraction(value)
    return number.numerator if number.denominator == 1 else ["/", number.numerator, number.denominator]


def relevant_years(year):
    return conjunction([">=", year, 2018], ["<=", year, 2025])


def rounded_equals(value, target):
    # SARA's reference implementation rounds the statutory amount to dollars.
    return conjunction([">=", value, ["-", target, ["/", 1, 2]]],
                       ["<", value, ["+", target, ["/", 1, 2]]])


ROMANS = ("i", "ii", "iii", "iv", "v")

# Each row is the upper bound, base tax, and marginal rate. Brackets begin
# strictly above the preceding upper bound. Values come from SARA section 1.
TAX_TABLE = {
    "a": ((36900, 0, "0.15"), (89150, 5535, "0.28"), (140000, 20165, "0.31"),
          (250000, "35928.50", "0.36"), (None, "75528.50", "0.396")),
    "b": ((29600, 0, "0.15"), (76400, 4440, "0.28"), (127500, 17544, "0.31"),
          (250000, 33385, "0.36"), (None, 77485, "0.396")),
    "c": ((22100, 0, "0.15"), (53500, 3315, "0.28"), (115000, 12107, "0.31"),
          (250000, 31172, "0.36"), (None, 79772, "0.396")),
    "d": ((18450, 0, "0.15"), (44575, "2767.50", "0.28"), (70000, "10082.50", "0.31"),
          (125000, "17964.25", "0.36"), (None, "37764.25", "0.396")),
}
AMOUNT = re.compile(r"\$\s*(\d[\d,]*(?:\.\d{1,2})?)(?![\d.]*\d)")
PERCENTAGE = re.compile(r"\bis (?:equal to )?(\d+)\s*(?:percent|%|(?=\.?$))", re.I)
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")


class Formula:
    def __init__(self, hypothesis):
        self.hypothesis = hypothesis
        self.variables = {}
        # A year can also be a dollar amount. Ignore both amounts and citations.
        words = AMOUNT.sub("", rsi_policy.CITATION.sub("", hypothesis))
        years = {int(match) for match in YEAR.findall(words)}
        self.year = next(iter(years)) if len(years) == 1 else None
        self.amounts = AMOUNT.findall(hypothesis)

    def field(self, name, meaning, sort="Bool"):
        self.variables[name] = {"type": sort, "meaning": meaning}
        return name

    def money(self, name, meaning):
        return self.field(name, meaning + " in dollars", "Real")

    def count(self, name, meaning):
        return self.field(name, meaning, "Int")

    def tax_year(self):
        return (self.year if self.year is not None else
                self.count("tax_year", "Calendar year in which the taxpayer's relevant taxable year begins"))

    def amount(self):
        if len(self.amounts) != 1:
            raise UnsupportedHypothesis("A hipótese deve indicar um único valor em dólares.")
        return dollars(self.amounts[0].replace(",", ""))

    def compare(self, value):
        text = self.hypothesis.casefold()
        operators = (("at most", "<="), ("at least", ">="), ("less than", "<"), ("more than", ">"))
        relation = next((operator for phrase, operator in operators if phrase in text), "=")
        return [relation, value, self.amount()]

    def married(self):
        return self.field("married", "Whether the taxpayer is married under §7703 for the relevant year, "
                          "accounting for legal separation and the relevant marital-status date")

    def joint(self):
        return self.field("joint_return", "Whether the taxpayer filed a joint return with their spouse for the relevant year")

    def surviving_spouse(self):
        return self.field("surviving_spouse", "Whether the narrative establishes that the taxpayer has surviving-spouse "
                          "status under §2(a) for the relevant year, rather than solely recording a death")

    def head_of_household(self):
        return self.field("head_of_household", "Whether the narrative establishes head-of-household status under §2(b) "
                          "for the taxpayer and relevant year")

    def dependent(self):
        return self.field("dependent", "Whether the narrative establishes that the person in the hypothesis is the "
                          "identified taxpayer's dependent under §152 for the relevant year")

    def section151_allowable(self):
        return self.field("section151_allowable", "Whether the taxpayer is entitled to a §151 deduction for the "
                          "person identified in the hypothesis in the relevant year")

    def allowable_to_other(self):
        return self.field("allowable_to_other", "Whether a §151 deduction for this individual is allowable to another "
                          "taxpayer for a taxable year beginning in the same calendar year")

    def adjusted_income(self):
        return self.money("adjusted_gross_income", "The taxpayer's adjusted gross income for the relevant year. "
                          "Use an unqualified income amount only when it is the operative income stated for that year")

    def household_cost(self):
        share = self.field("household_cost_share", "Fraction from 0 to 1 of household maintenance costs furnished "
                           "by the taxpayer for the relevant year", "Real")
        return [">", share, ["/", 1, 2]]

    def filing_categories(self):
        married, joint, survivor, head = self.married(), self.joint(), self.surviving_spouse(), self.head_of_household()
        return {
            "a": disjunction(conjunction(married, joint), survivor),
            "b": head,
            "c": conjunction(["not", married], ["not", survivor], ["not", head]),
            "d": conjunction(married, ["not", joint]),
        }

    def tax_bracket(self, category, index, income, amount):
        rows = TAX_TABLE[category]
        lower = rows[index - 1][0] if index else 0
        upper, base, rate = rows[index]
        taxable_base = ["+", dollars(base), ["*", ["-", income, lower], dollars(rate)]]
        compare = (["=", taxable_base, amount] if "." in self.amounts[0] else rounded_equals(taxable_base, amount))
        bounds = [[">", income, lower]] if index else [[">=", income, 0]]
        if upper is not None:
            bounds.append(["<=", income, upper])
        return conjunction(*bounds, compare)

    def tax(self, ref):
        income = self.money("taxable_income", "Taxable income of the taxpayer or joint filers in the hypothesis "
                            "for the specified year. Use an expressly stated taxable-income figure")
        target = self.amount()
        match = re.fullmatch(r"1(?:\(([a-d])\)(?:\(([12]|i{1,3}|iv|v)\))?)?", ref)
        if not match:
            return None
        group, clause = match.groups()
        if clause in ROMANS:
            # A claim limited to a bracket checks the schedule's bracket and amount.
            return self.tax_bracket(group, ROMANS.index(clause), income, target)
        if clause and group != "a":
            return None
        categories = self.filing_categories()
        if clause == "1":
            categories["a"] = conjunction(self.married(), self.joint())
        elif clause == "2":
            categories["a"] = self.surviving_spouse()
        groups = (group,) if group else tuple(categories)
        return disjunction(*(conjunction(
            categories[key], disjunction(*(self.tax_bracket(key, index, income, target) for index in range(len(ROMANS))))
        ) for key in groups))

    def marital(self, clause=""):
        separated = self.field("legally_separated", "Whether the taxpayer was legally separated from the spouse "
                               "under a divorce or separate-maintenance decree")
        cost = self.household_cost()
        separate = self.field("separate_return", "Whether the taxpayer filed a separate return in the relevant year")
        own_home = self.field("own_home", "Whether this was the taxpayer's own home during the relevant year")
        child_home = self.field("child_lived_half_year", "Whether the child in the household had its principal "
                                "abode there for more than half of the taxpayer's taxable year")
        spouse_absent = self.field("spouse_absent_last_six_months", "Whether the spouse was not a member of the "
                                   "taxpayer's household throughout the last six months of the taxable year")
        home_condition = conjunction(self.married(), separate, own_home, child_home, self.section151_allowable())
        alternatives = {
            "(a)(1)": self.field("married_at_checkpoint", "Whether the taxpayer was married at the close of the "
                                "taxable year, or at the spouse's death if the spouse died during that year"),
            "(a)(2)": separated,
            "(b)(1)": home_condition,
            "(b)(2)": cost,
            "(b)(3)": spouse_absent,
            "(b)": conjunction(home_condition, cost, spouse_absent),
        }
        alternatives["(a)"] = conjunction(alternatives["(a)(1)"], ["not", separated])
        alternatives[""] = alternatives["(a)"]
        return alternatives.get(clause)

    def family_tax_status(self, clause):
        own_home = self.field("own_home", "Whether the taxpayer maintained this household as their own home")
        cost = self.household_cost()
        full_abode = self.field("full_year_household_abode", "Whether the person in question lived as a member of "
                                "the taxpayer's household and had their principal abode there for the whole year")
        half_abode = self.field("half_year_household_abode", "Whether that person's principal abode as a member "
                                "of the taxpayer's household was there for more than half of the taxable year")
        death = self.field("spouse_died_prior_two_years", "Whether the spouse died in one of the two years "
                           "immediately preceding the year in the hypothesis")
        child_relation = self.field("son_daughter_or_stepchild", "Whether the person is the taxpayer's son, "
                                    "daughter, stepson, or stepdaughter")
        remarriage = self.field("remarried", "Whether the taxpayer remarried before the close of the relevant year")
        could_joint = self.field("could_file_jointly_in_death_year", "Whether the spouses could have filed jointly "
                                 "for the year of death, including the restriction on either spouse being a nonresident alien")
        spouse_household = conjunction(own_home, cost, full_abode, child_relation,
                                       self.dependent(), self.section151_allowable())
        spouse_test = conjunction(death, spouse_household, ["not", remarriage], could_joint)
        qualifying_child = self.field("qualifying_child", "Whether the narrative establishes qualifying-child status "
                                      "under §152(c) for this person and taxpayer in the relevant year")
        child_married = self.field("child_married", "Whether the qualifying child was married at the end of the "
                                   "taxpayer's taxable year")
        joint_bar = self.field("child_joint_return_bar", "Whether §152(b)(2) bars treating this child as a dependent "
                               "because the child and their spouse filed a joint return for the aligned year")
        child_route = conjunction(qualifying_child, ["not", conjunction(child_married, joint_bar)])
        dependent_route = conjunction(self.dependent(), self.section151_allowable())
        household_route = conjunction(own_home, cost, half_abode, disjunction(child_route, dependent_route))
        parent_route = conjunction(cost, self.field("parent_abode", "Whether the taxpayer's father or mother had "
                                   "their principal abode in the maintained household for the full taxable year"),
                                   self.section151_allowable())
        separated = self.field("legally_separated", "Whether the spouses were legally separated under a decree "
                               "of divorce or separate maintenance")
        spouse_nonresident = self.field("spouse_nonresident", "Whether the taxpayer's spouse was a nonresident "
                                        "alien at any point of the relevant year")
        spouse_death = self.field("spouse_died_this_year", "Whether the taxpayer's spouse died during the relevant year")
        nonresident = self.field("nonresident_alien", "Whether the taxpayer was a nonresident alien during the year")
        only_household = self.field("only_household_dependency", "Whether this person is the taxpayer's dependent "
                                    "solely through the household-member rule of §152(d)(2)(H)")
        head_basics = conjunction(["not", self.married()], ["not", self.surviving_spouse()],
                                  disjunction(household_route, parent_route))
        head_test = conjunction(head_basics, ["not", nonresident], ["not", only_household])
        rules = {
            "(a)": spouse_test, "(a)(1)": conjunction(death, spouse_household),
            "(a)(1)(a)": death, "(a)(1)(b)": spouse_household,
            "(a)(1)(b)(i)": child_relation, "(a)(1)(b)(ii)": self.section151_allowable(),
            "(a)(2)": disjunction(remarriage, ["not", could_joint]),
            "(a)(2)(a)": remarriage, "(a)(2)(b)": could_joint,
            "(b)": head_test, "(b)(1)": head_basics, "(b)(1)(a)": household_route,
            "(b)(1)(a)(i)": child_route, "(b)(1)(a)(i)(i)": child_married,
            "(b)(1)(a)(i)(ii)": joint_bar, "(b)(1)(a)(ii)": dependent_route, "(b)(1)(b)": parent_route,
            "(b)(2)": disjunction(separated, spouse_nonresident, conjunction(spouse_death, ["not", spouse_nonresident])),
            "(b)(2)(a)": separated, "(b)(2)(b)": spouse_nonresident,
            "(b)(2)(c)": conjunction(spouse_death, ["not", spouse_nonresident]),
            "(b)(3)": disjunction(nonresident, only_household),
            "(b)(3)(a)": nonresident, "(b)(3)(b)": only_household,
        }
        return rules.get(clause)

    def dependency(self, clause):
        relation = {
            "a": self.field("child_or_descendant", "Whether the person is a child or descendant of the taxpayer"),
            "b": self.field("sibling_or_stepsibling", "Whether the person is the taxpayer's sibling or stepsibling"),
            "c": self.field("parent_or_ancestor", "Whether the person is a parent or ancestor of the taxpayer"),
            "d": self.field("stepparent", "Whether the person is the taxpayer's stepfather or stepmother"),
            "e": self.field("child_of_sibling", "Whether the person is a son or daughter of the taxpayer's sibling"),
            "f": self.field("sibling_of_parent", "Whether the person is a sibling of the taxpayer's father or mother"),
            "g": self.field("specified_in_law", "Whether the person has one of the in-law relationships listed in §152(d)(2)(G)"),
            "h": conjunction(self.field("full_year_household_member", "Whether this person's principal abode was "
                                        "with the taxpayer as a household member for the full taxable year"),
                             ["not", self.field("spouse_during_year", "Whether the person was actually the "
                                                "taxpayer's spouse at any time in the taxable year")]),
        }
        child_relationship = disjunction(relation["a"], self.field("sibling_or_descendant", "Whether the person "
                                         "is a sibling or stepsibling of the taxpayer or a descendant of either"))
        all_relationships = disjunction(*relation.values())
        shared = self.field("shared_abode_share", "Fraction from 0 to 1 of the taxpayer's taxable year during "
                            "which the person and taxpayer shared their principal abode", "Real")
        half_year = [">", shared, ["/", 1, 2]]
        age = self.count("person_age", "Age of the person being claimed at the end of the relevant taxable year")
        older = self.field("younger_than_taxpayer", "Whether the person being claimed is younger than the taxpayer")
        age_test = conjunction(older, ["<", age, 25])
        joint = self.field("person_joint_return", "Whether the person being claimed filed a joint return with "
                           "their spouse in the aligned taxable year")
        non_refund = self.field("person_non_refund_joint_return", "Whether the person being claimed filed a joint "
                                "return for a purpose other than claiming a refund in the aligned taxable year")
        has_no_income = self.field("person_no_income", "Whether the person being claimed had no income for the calendar year")
        other_child = self.field("qualifying_child_of_another", "Whether the narrative establishes that the person "
                                 "is a qualifying child of another taxpayer in the aligned year")
        disqualified = self.field("taxpayer_is_other_dependent", "Whether the taxpayer is themself a dependent of "
                                  "another taxpayer for a taxable year beginning in the same calendar year")
        child = conjunction(child_relationship, half_year, age_test, ["not", non_refund])
        relative = conjunction(all_relationships, has_no_income, ["not", disjunction(child, other_child)])
        dependent = conjunction(["not", disqualified], ["not", joint], disjunction(child, relative))
        rules = {
            "": dependent, "(a)": dependent, "(a)(1)": child, "(a)(2)": relative,
            "(b)": disjunction(disqualified, joint), "(b)(1)": disqualified, "(b)(2)": joint,
            "(c)": child, "(c)(1)": child, "(c)(1)(a)": child_relationship, "(c)(1)(b)": half_year,
            "(c)(1)(c)": age_test, "(c)(1)(e)": ["not", non_refund], "(c)(2)": child_relationship,
            "(c)(2)(a)": relation["a"], "(c)(2)(b)": child_relationship[2], "(c)(3)": age_test,
            "(d)": relative, "(d)(1)": relative, "(d)(1)(a)": all_relationships,
            "(d)(1)(b)": has_no_income, "(d)(1)(d)": ["not", disjunction(child, other_child)],
            "(d)(2)": all_relationships,
        }
        if self.year is not None:
            relation["d"] = conjunction(relation["d"], self.field("stepparent_at_year_start",
                                         "Whether the step-parent relationship began before the start of the stated "
                                         "year and remained in effect at that time"))
        rules.update({f"(d)(2)({letter})": rule for letter, rule in relation.items()})
        return rules.get(clause)

    def thresholds(self):
        categories = self.filing_categories()
        return tuple(zip(categories.values(), (300000, 275000, 250000, 150000), strict=True))

    def limitation(self, clause):
        if clause == "(f)":
            return relevant_years(self.tax_year())
        thresholds = self.thresholds()
        if clause in ("(b)", "(b)(1)") and not self.amounts:
            return disjunction(*(item[0] for item in thresholds))
        if clause in tuple(f"(b)(1)({letter})" for letter in "abcd"):
            category, threshold = thresholds["abcd".index(clause[-2])]
            return conjunction(category, self.compare(threshold)) if self.amounts else category
        if clause in ("(b)", "(b)(1)"):
            return disjunction(*(conjunction(category, self.compare(threshold)) for category, threshold in thresholds))
        if clause not in ("", "(a)", "(a)(1)", "(a)(2)"):
            return None
        income = self.adjusted_income()
        cap = ["*", ["/", 4, 5], self.money("itemized_deductions", "Total itemized deductions otherwise "
                                            "allowable to the taxpayer for the relevant year")]
        target = self.amount() if self.amounts else None
        alternatives = []
        for category, threshold in thresholds:
            excess = ["*", ["/", 3, 100], ["-", income, threshold]]
            # An isolated paragraph tests its operand, while the parent tests the lesser amount.
            amount = {"(a)(1)": excess, "(a)(2)": cap}.get(clause, minimum(excess, cap))
            applies = conjunction(category, [">", income, threshold])
            alternatives.append(applies if target is None else conjunction(applies, rounded_equals(amount, target)))
        return conjunction(["not", relevant_years(self.tax_year())], disjunction(*alternatives))

    def exemption_for_spouse(self):
        return conjunction(
            self.field("has_spouse", "Whether the person in question is the taxpayer's spouse"),
            ["not", self.joint()],
            self.field("spouse_no_gross_income", "Whether the spouse had zero gross income for the aligned calendar year"),
            ["not", self.field("spouse_other_taxpayer_dependent", "Whether the spouse is another taxpayer's dependent "
                               "for the aligned calendar year")],
        )

    def phaseout(self, threshold, separately, income):
        income_excess = ["-", income, threshold]
        step = 1250 if separately else 2500
        # The nth step is due when excess is strictly greater than (n-1)*step.
        return ["+", *(["ite", [">", income_excess, index * step], 2, 0] for index in range(50))]

    def exemptions(self, clause):
        barred = self.allowable_to_other()
        zero_year = relevant_years(self.tax_year())
        if clause == "(d)(2)":
            return conjunction(barred, self.compare(0)) if self.amounts else barred
        if clause == "(d)(5)":
            return conjunction(zero_year, self.compare(0)) if self.amounts else zero_year
        if clause in ("(b)", "(c)"):
            membership = self.exemption_for_spouse() if clause == "(b)" else self.dependent()
            return conjunction(membership, self.compare(self.exemption_amount())) if self.amounts else membership
        if clause in ("(d)(3)", "(d)(3)(a)", "(d)(3)(b)"):
            income = self.adjusted_income()
            percentage = PERCENTAGE.search(rsi_policy.CITATION.sub("", self.hypothesis))
            if clause == "(d)(3)(b)" and not percentage:
                raise UnsupportedHypothesis("A hipótese de percentual deve declarar o percentual alegado.")
            return disjunction(*(conjunction(
                category, [">", income, threshold] if clause != "(d)(3)(b)" else True,
                ["=", self.phaseout(threshold, index == 3, income), int(percentage[1])] if percentage
                else self.compare(self.exemption_amount()) if self.amounts else True
            ) for index, (category, threshold) in enumerate(self.thresholds())))
        if clause in ("(d)", "(d)(1)"):
            return self.compare(self.exemption_amount()) if self.amounts else True
        if clause in ("", "(a)"):
            if not self.amounts:
                return self.field("individual", "Whether the taxpayer is a natural person")
            # Count factual allowances, with the statute providing amount and phaseout.
            count = self.count("exemptions_allowed_count", "Number of personal exemptions allowed for the "
                               "taxpayer, spouse and dependents in the relevant year, from an expressly stated "
                               "count or distinct allowances in the narrative")
            return self.compare(["*", count, self.exemption_amount()])
        return None

    def exemption_amount(self):
        income = self.adjusted_income()
        amount = 2000
        for index, (category, threshold) in reversed(tuple(enumerate(self.thresholds()))):
            rate = self.phaseout(threshold, index == 3, income)
            amount = ["ite", category, ["*", 2000, ["/", ["-", 100, rate], 100]], amount]
        return ["ite", disjunction(self.allowable_to_other(), relevant_years(self.tax_year())), 0, amount]

    def deduction(self, clause):
        year = self.tax_year()
        special = relevant_years(year)
        head, joint, survivor = self.head_of_household(), self.joint(), self.surviving_spouse()
        joint_or_survivor = disjunction(joint, survivor)
        base_other = ["ite", special, 12000, 3000]
        base_head = ["ite", special, 18000, 4400]
        base_joint = ["*", 2, base_other]
        base = ["ite", joint_or_survivor, base_joint, ["ite", head, base_head, base_other]]
        cap_floor = 500
        earned = self.money("earned_income", "The individual's earned income for the relevant year")
        cap_earned = ["+", 250, earned]
        cap = maximum(cap_floor, cap_earned)
        basic = ["ite", self.allowable_to_other(), minimum(cap, base), base]
        alone = conjunction(["not", self.married()], ["not", survivor])
        rate = ["ite", alone, 750, 600]
        age = self.field("taxpayer_age_65", "Whether the taxpayer attained age 65 before the end of the taxable year")
        age_spouse = conjunction(
            self.field("spouse_age_65", "Whether the taxpayer's spouse attained age 65 before the end of the taxable year"),
            self.field("spouse_exemption_allowed", "Whether the narrative establishes allowance of the additional "
                       "spouse exemption under §151(b) for the relevant year"),
        )
        blind = self.field("taxpayer_blind", "Whether the taxpayer was blind at the close of the taxable year")
        blind_spouse = conjunction(
            self.field("spouse_blind", "Whether the taxpayer's spouse was blind at year close or at death if the "
                       "spouse died in that taxable year"),
            self.field("spouse_exemption_allowed", "Whether the narrative establishes allowance of the additional "
                       "spouse exemption under §151(b) for the relevant year"),
        )
        additional = ["+", *(["ite", fact, rate, 0] for fact in (age, age_spouse, blind, blind_spouse))]
        separately_itemized = self.field("separate_return_either_spouse_itemizes", "Whether the taxpayer filed "
                                         "separately and either spouse itemized deductions")
        separate_ban = conjunction(self.married(), separately_itemized)
        alien_ban = self.field("nonresident_alien", "Whether the taxpayer was a nonresident alien individual")
        entity_ban = self.field("ineligible_entity_type", "Whether the taxpayer is an estate, trust, common trust "
                                "fund, or partnership")
        ineligible = disjunction(separate_ban, alien_ban, entity_ban)
        standard = ["ite", ineligible, 0, ["+", basic, additional]]
        itemizes = self.field("itemizes", "Whether the taxpayer elected to itemize deductions for the relevant year")
        itemized = self.money("itemized_deductions", "Allowed itemized deductions for the relevant taxable year")
        gross = self.money("gross_income", "Gross income of the taxpayer for the relevant taxable year")
        standard_input = self.money("stated_standard_deduction", "Standard deduction allowed for the relevant "
                                    "taxable year when expressly supplied")
        use_stated_deduction = self.field("standard_deduction_stated", "Whether the narrative expressly supplies "
                                          "the allowed standard deduction for the relevant taxable year")
        exemptions = self.money("allowed_exemptions", "Total personal exemptions allowed under §151 for the relevant year")
        taxable_itemized = maximum(0, ["-", gross, ["+", itemized, exemptions]])
        taxable_standard = maximum(0, ["-", self.adjusted_income(), [
            "+", ["ite", use_stated_deduction, standard_input, standard], exemptions]])
        pretax = ["ite", itemizes, taxable_itemized, taxable_standard]
        amount_rules = {
            "": pretax, "(a)": taxable_itemized, "(b)": taxable_standard, "(b)(1)": standard, "(b)(2)": exemptions,
            "(c)": standard, "(c)(1)": standard, "(c)(1)(a)": basic, "(c)(1)(b)": additional,
            "(c)(2)": basic, "(c)(2)(a)": base_joint, "(c)(2)(a)(i)": base_joint, "(c)(2)(a)(ii)": base_joint,
            "(c)(2)(b)": base_head, "(c)(2)(c)": base_other, "(c)(3)": additional,
            "(c)(5)": cap, "(c)(5)(a)": cap_floor, "(c)(5)(b)": cap_earned,
            "(c)(6)": 0, "(c)(6)(a)": 0, "(c)(6)(b)": 0, "(c)(6)(d)": 0,
            "(c)(7)": base, "(c)(7)(i)": 18000, "(c)(7)(ii)": 12000,
            "(f)": additional, "(f)(1)": ["+", ["ite", age, rate, 0], ["ite", age_spouse, rate, 0]],
            "(f)(1)(a)": rate, "(f)(1)(b)": rate, "(f)(2)": ["+", ["ite", blind, rate, 0], ["ite", blind_spouse, rate, 0]],
            "(f)(2)(a)": rate, "(f)(2)(b)": rate, "(f)(3)": additional,
        }
        conditions = {
            "(b)": ["not", itemizes], "(c)(2)(a)": joint_or_survivor, "(c)(2)(a)(i)": joint,
            "(c)(2)(a)(ii)": survivor, "(c)(2)(b)": head, "(c)(2)(c)": ["not", disjunction(joint_or_survivor, head)],
            "(c)(5)": self.allowable_to_other(), "(c)(5)(a)": self.allowable_to_other(), "(c)(5)(b)": self.allowable_to_other(),
            "(c)(6)": ineligible, "(c)(6)(a)": separate_ban, "(c)(6)(b)": alien_ban, "(c)(6)(d)": entity_ban,
            "(c)(7)": special, "(c)(7)(i)": special, "(c)(7)(ii)": special,
            "(f)": disjunction(age, age_spouse, blind, blind_spouse),
            "(f)(1)": disjunction(age, age_spouse), "(f)(1)(a)": age, "(f)(1)(b)": age_spouse,
            "(f)(2)": disjunction(blind, blind_spouse), "(f)(2)(a)": blind, "(f)(2)(b)": blind_spouse,
            "(f)(3)": alone, "(g)": self.marital("(a)"),
        }
        deduction = self.field("is_allowable_deduction", "Whether the specific deduction named in the hypothesis "
                               "is allowable under the chapter")
        above_line = self.field("deduction_in_agi", "Whether that deduction is allowable in arriving at adjusted gross income")
        personal = self.field("personal_exemption_deduction", "Whether that deduction is a personal exemption under §151")
        conditions.update({"(d)": conjunction(deduction, ["not", above_line], ["not", personal]),
                           "(d)(1)": conjunction(deduction, above_line), "(d)(2)": conjunction(deduction, personal)})
        if self.amounts and clause in amount_rules:
            return conjunction(conditions.get(clause, True), self.compare(amount_rules[clause]))
        return conditions.get(clause)

    def program(self, rule):
        if rule is None:
            raise UnsupportedHypothesis("A proposição não tem uma formulação determinística disponível.")
        needed = set()

        def collect(expression):
            if isinstance(expression, list):
                for operand in expression[1:]:
                    collect(operand)
            elif isinstance(expression, str):
                needed.add(expression)

        collect(rule)
        program = {"target": self.hypothesis, "rule": rule,
                   "variables": {name: value for name, value in self.variables.items() if name in needed}}
        return rsi_compile.normalize(program, "json")


def compile_hypothesis(hypothesis):
    """Compile one quoted SARA provision without facts, labels, or an LLM."""
    refs = rsi_policy.cited_sections(hypothesis)
    if len(refs) != 1:
        raise UnsupportedHypothesis("Esperava uma única referência ao estatuto na hipótese.")
    ref = next(iter(refs))
    root, _, suffix = ref.partition("(")
    clause = "(" + suffix if suffix else ""
    formula = Formula(hypothesis)
    if root in ("3301", "3306"):
        from sara_statute_employment import Employment

        return formula.program(Employment(formula).compile(root, clause))
    if root == "1":
        return formula.program(formula.tax(ref))
    sections = {"2": formula.family_tax_status, "63": formula.deduction, "68": formula.limitation,
                "151": formula.exemptions, "152": formula.dependency, "7703": formula.marital}
    if root not in sections:
        raise UnsupportedHypothesis(f"Seção {root} não pertence ao estatuto do SARA.")
    if root == "2" and not clause:
        raise UnsupportedHypothesis("A seção 2 reúne definições diferentes. Indique a subseção.")
    return formula.program(sections[root](clause))
