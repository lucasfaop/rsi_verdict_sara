"""Wage, employment, and employer formulas for SARA's FUTA provisions."""

from sara_statute import conjunction, disjunction, minimum, rounded_equals


class Employment:
    def __init__(self, formula):
        self.formula = formula
        self.field = formula.field
        self.money = formula.money
        self.count = formula.count

    def annual_threshold(self, key, measure, threshold, *, count=False):
        field = self.count if count else self.money
        current = field(key + "_current_year", measure + " in the calendar year in the hypothesis")
        prior = field(key + "_preceding_year", measure + " in the calendar year immediately preceding it")
        return disjunction([">=", current, threshold], [">=", prior, threshold])

    def domestic_service(self):
        return self.field("domestic_service", "Whether the service was domestic service in a private home, "
                          "local college club, or local chapter of a college fraternity or sorority")

    def employer(self):
        general = self.annual_threshold("covered_wages", "Total statutory wages excluding the domestic service "
                                        "specified in §3306(a)(3)", 1500)
        general_weeks = self.annual_threshold("covered_work_weeks", "Number of distinct calendar weeks with "
                                              "at least one day of covered employment by at least one employee, "
                                              "excluding the domestic service in §3306(a)(3)", 10, count=True)
        agricultural = self.annual_threshold("agricultural_wages", "Total statutory wages paid for agricultural labor", 20000)
        agricultural_weeks = self.annual_threshold("agricultural_work_weeks", "Number of distinct calendar weeks "
                                                   "with at least one day during which at least five people "
                                                   "performed covered agricultural employment for this person", 10, count=True)
        domestic = self.annual_threshold("domestic_cash_wages", "Total cash wages for qualifying domestic service "
                                         "as defined in §3306(a)(3)", 1000)
        tests = {"(1)": disjunction(general, general_weeks), "(1)(a)": general, "(1)(b)": general_weeks,
                 "(2)": disjunction(agricultural, agricultural_weeks), "(2)(a)": agricultural,
                 "(2)(b)": agricultural_weeks, "(3)": domestic}
        tests[""] = disjunction(tests["(1)"], tests["(2)"], tests["(3)"])
        tests["(4)"] = conjunction(tests["(3)"], ["not", self.domestic_service()],
                                    ["not", disjunction(tests["(1)"], tests["(2)"])])
        return tests

    def wages(self):
        noncash = self.field("noncash_payment", "Whether this particular payment was made in a medium other than cash")
        agricultural = self.field("agricultural_labor", "Whether this specific service was agricultural labor")
        prior = self.money("previous_remuneration", "Covered remuneration already paid by the same employer to "
                           "the same employee earlier in the relevant calendar year, excluding the named statutory exceptions")
        threshold = [">=", prior, 7000]
        benefit_plan = self.field("employer_benefit_plan", "Whether this payment was made under an employer plan "
                                  "or system covering employees generally or a defined class, or their dependents")
        payment_to_beneficiary = self.field("payment_to_employee_or_dependent", "Whether this payment was made "
                                            "to or on behalf of this employee or one of their dependents")
        sickness = self.field("payment_for_sickness_or_disability", "Whether the specified payment was on "
                              "account of sickness or accident disability")
        death = self.field("payment_on_account_of_death", "Whether the specified payment was on account of death")
        benefits = conjunction(benefit_plan, payment_to_beneficiary)
        ended_at_payment = self.field("at_or_after_termination", "Whether this payment occurred at or after the "
                                      "employee's employment relationship terminated")
        death_termination = self.field("terminated_due_to_death", "Whether the employment relationship ended because of death")
        disability_termination = self.field("terminated_due_to_disability_retirement", "Whether employment "
                                            "terminated because the employee retired for disability")
        continuation = self.field("would_pay_without_termination", "Whether the same payment would have been made "
                                  "even if employment had not ended")
        termination = conjunction(ended_at_payment, disjunction(death_termination, disability_termination))
        outside_business = self.field("service_outside_business", "Whether this service fell outside the employer's "
                                      "trade or business")
        to_employee = self.field("payment_to_employee", "Whether this remuneration was paid to an employee")
        estate = self.field("paid_to_estate_or_survivor", "Whether this payment was made to the deceased former "
                            "employee's estate or survivor")
        after_year = self.field("after_employee_death_year", "Whether the payment occurred after the calendar "
                                 "year in which the former employee died")
        payment_for_service = self.field("remuneration_for_covered_employment", "Whether payment was remuneration "
                                         "for services covered as employment under §3306(c), including the "
                                         "cash value of noncash remuneration")
        tests = {"(1)": threshold, "(2)": conjunction(benefits, disjunction(sickness, death)),
                 "(2)(a)": conjunction(benefits, sickness), "(2)(c)": conjunction(benefits, death),
                 "(7)": conjunction(noncash, to_employee, outside_business),
                 "(10)": conjunction(termination, benefit_plan, payment_to_beneficiary, ["not", continuation]),
                 "(10)(a)": termination, "(10)(a)(i)": conjunction(ended_at_payment, death_termination),
                 "(10)(a)(ii)": conjunction(ended_at_payment, disability_termination), "(10)(b)": benefit_plan,
                 "(11)": conjunction(agricultural, noncash), "(15)": conjunction(estate, after_year)}
        excluded = [tests[key] for key in ("(1)", "(2)", "(7)", "(10)", "(11)", "(15)")]
        tests[""] = conjunction(payment_for_service, ["not", disjunction(*excluded)])
        return tests

    def employment(self):
        employee_service = self.field("service_as_employee", "Whether the named individual performed this "
                                      "specific service as an employee of the identified employer")
        in_us = self.field("work_in_united_states", "Whether the specified service was performed in the United States")
        exception_country = self.field("work_in_contiguous_agreement_country", "Whether the service was "
                                       "performed in a country contiguous with the United States and covered "
                                       "by an unemployment-compensation agreement with the United States")
        citizen = self.field("worker_us_citizen", "Whether the worker was a United States citizen while performing the service")
        american = self.field("american_employer", "Whether the service was for an American employer")
        domestic_coverage = conjunction(employee_service, in_us)
        foreign_coverage = conjunction(employee_service, ["not", in_us], ["not", exception_country], citizen, american)
        agricultural = self.field("agricultural_labor", "Whether this specific service was agricultural labor")
        cash_agri = self.annual_threshold("agricultural_cash_remuneration", "Cash remuneration paid for "
                                         "agricultural labor, including the labor specified by §3306(c)(1)(B)", 20000)
        weeks_agri = self.annual_threshold("agricultural_remuneration_weeks", "Distinct calendar weeks with "
                                          "a day on which at least five people performed agricultural labor "
                                          "for the employer, including workers admitted under §3306(c)(1)(B)",
                                          10, count=True)
        agri_override = disjunction(cash_agri, weeks_agri)
        visa = self.field("alien_admitted_for_agriculture", "Whether the worker was an alien admitted under the "
                          "immigration provisions specified in §3306(c)(1)(B) to perform agricultural labor")
        agricultural_exclusion = conjunction(agricultural, ["not", conjunction(agri_override, ["not", visa])])
        domestic_cash = self.annual_threshold("domestic_cash_remuneration", "Cash remuneration paid to "
                                             "individuals in the domestic service described in §3306(c)(2)", 1000)
        domestic_exclusion = conjunction(self.domestic_service(), ["not", domestic_cash])
        employer_is_child_or_spouse = self.field("employer_is_worker_child_or_spouse", "Whether the employer is "
                                                 "the worker's son, daughter, or spouse")
        employer_is_parent = self.field("employer_is_worker_parent", "Whether the employer is the worker's "
                                        "father or mother")
        age = self.count("worker_age_during_service", "Worker's age in completed years during the relevant service")
        family_exclusion = conjunction(employee_service,
                                       disjunction(employer_is_child_or_spouse, conjunction(employer_is_parent, ["<", age, 21])))
        school = self.field("employment_by_school", "Whether the service was in the employ of the school, "
                            "college or university in question")
        student = self.field("worker_attends_employing_school", "Whether the worker was enrolled and regularly "
                              "attended classes at the institution employing them")
        student_spouse = self.field("spouse_attends_employing_school", "Whether the worker's spouse was "
                                     "enrolled and regularly attended classes at the institution employing the worker")
        hospital = self.field("employment_by_hospital", "Whether the service was in the employ of the hospital in question")
        patient = self.field("patient_at_employing_hospital", "Whether the worker performed service while a "
                             "patient of that same hospital")
        nurse = self.field("employed_as_student_nurse", "Whether the worker served as a student nurse in the "
                           "employ of a hospital or a nurses' training school")
        nurse_classes = self.field("attends_nurses_training_school", "Whether the student nurse was enrolled "
                                   "and regularly attended classes in a nurses' training school")
        teaching = conjunction(school, disjunction(student, student_spouse))
        hospital_patient = conjunction(hospital, patient)
        tests = {
            "(a)": domestic_coverage, "(b)": foreign_coverage,
            "(1)": agricultural_exclusion, "(1)(a)": agri_override, "(1)(a)(i)": cash_agri,
            "(1)(a)(ii)": weeks_agri, "(1)(b)": ["not", conjunction(agricultural, visa)],
            "(2)": domestic_exclusion, "(5)": family_exclusion,
            "(5)(a)": conjunction(employee_service, employer_is_child_or_spouse),
            "(5)(b)": conjunction(employee_service, employer_is_parent, ["<", age, 21]),
            "(6)": self.field("federal_government_employment", "Whether the service was performed in the "
                              "employ of the United States Government"),
            "(7)": self.field("state_government_employment", "Whether the service was performed in the employ "
                              "of a state government or its political subdivision"),
            "(10)": disjunction(teaching, hospital_patient), "(10)(a)": teaching,
            "(10)(a)(i)": conjunction(school, student), "(10)(a)(ii)": conjunction(school, student_spouse),
            "(10)(b)": hospital_patient,
            "(11)": self.field("foreign_government_employment", "Whether the service was performed in the "
                               "employ of a foreign government"),
            "(13)": conjunction(nurse, nurse_classes),
            "(16)": self.field("international_organization_employment", "Whether service was performed in the "
                               "employ of an international organization"),
            "(21)": self.field("penal_institution_commitment", "Whether the person was committed to a penal "
                               "institution while performing the service"),
        }
        exclusions = [tests[f"({number})"] for number in (1, 2, 5, 6, 7, 10, 11, 13, 16, 21)]
        tests[""] = conjunction(disjunction(domestic_coverage, foreign_coverage),
                                ["not", disjunction(*exclusions)])
        return tests

    def compile(self, root, clause):
        if root == "3301":
            if clause:
                return None
            # The scalar input is a payroll aggregate, not a tax amount.
            wages = self.money("total_taxable_wages", "Annual total statutory wages for covered employment. "
                               "Use a stated total statutory wage base or sum the per-worker annual covered "
                               "wages after applying the $7,000 cap to each worker. Do not use the tax claimed")
            eligible = self.field("statutory_employer", "Whether the narrative establishes that this employer "
                                  "is an employer under §3306(a) for the calendar year")
            amount = self.formula.amount()
            return conjunction(eligible, rounded_equals(["*", wages, ["/", 6, 100]], amount))
        if not clause:
            hypothesis = self.formula.hypothesis.casefold()
            if "employer" in hypothesis:
                clause = "(a)"
            elif "wage" in hypothesis or "remuneration" in hypothesis:
                clause = "(b)"
            elif "employment" in hypothesis:
                clause = "(c)"
        tables = {"(a)": self.employer, "(b)": self.wages, "(c)": self.employment}
        branch, tail = clause[:3], clause[3:]
        if branch not in tables:
            return None
        if branch == "(b)" and tail == "(1)" and "wage base" in self.formula.hypothesis.casefold() and self.formula.amounts:
            annual = self.money("worker_annual_covered_remuneration", "The worker's covered remuneration from the "
                                "same employer in the relevant calendar year before the wage-base cap")
            return self.formula.compare(minimum(annual, 7000))
        return tables[branch]().get(tail)
