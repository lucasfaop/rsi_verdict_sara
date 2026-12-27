"""Normalize RSI compiler output to the expression format consumed by VERDICT."""
import ast

import rsi_policy
import run


PSEUDOCODE = run.COMPILE.split("\nAn expression", 1)[0].replace(
    '"rule": expression', '"rule": "logical expression"'
) + """
Write rule as a JSON string containing one infix expression in this grammar:
- declared variable names, integer literals, True and False;
- arithmetic +, -, *, /, unary minus and parentheses;
- comparisons ==, <, <=, >, >=, including chains such as low < amount <= high;
- boolean and, or, not;
- conditional expressions such as rate_a if qualifies else rate_b.
Use exact fractions such as 3 / 5 for decimal constants. Do not use function
calls, assignments or statements. The final expression must be Boolean.
If supplementary guidance gives a template as JSON lists, express it in infix form.
Example rule: "2 * amount_paid > total_cost and qualifies"."""

PROMPTS = {"json": run.COMPILE, "pseudocode": PSEUDOCODE}
REPAIR = """The previous compilation failed local validation. Use validation_error
and rejected_program as diagnostic data. Return a complete corrected JSON object
in the same output format, grounded in the original statutes and hypothesis."""

OPERATORS = {
    ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/",
    ast.And: "and", ast.Or: "or", ast.Not: "not", ast.USub: "-",
    ast.Eq: "=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
}
BOOLEAN_OPERATORS = {"and", "or", "not"}
COMPARISONS = {"=", "<", "<=", ">", ">="}
NUMERIC_TYPES = {"Int", "Real"}
MIN_ARITY = dict.fromkeys(run.OPS, 2) | dict.fromkeys(("and", "or", "not", "+", "-", "*"), 1) | {"ite": 3}
EXACT_ARITY = {"not": 1, "ite": 3}


def parse_pseudocode(source, variables):
    if not isinstance(source, str) or not source.strip() or not source.isascii():
        raise ValueError("rule deve ser uma expressão de pseudocódigo em texto ASCII.")
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Pseudocódigo inválido na linha {exc.lineno}, coluna {exc.offset}: {exc.msg}") from exc

    def translate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, bool):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in variables:
                raise ValueError(f"Variável não declarada em rule: {node.id}")
            return node.id
        if isinstance(node, (ast.BinOp, ast.UnaryOp, ast.BoolOp)) and type(node.op) in OPERATORS:
            operator = OPERATORS[type(node.op)]
            if isinstance(node, ast.BinOp):
                return [operator, translate(node.left), translate(node.right)]
            if isinstance(node, ast.UnaryOp):
                return [operator, translate(node.operand)]
            return [operator, *(translate(value) for value in node.values)]
        if isinstance(node, ast.Compare) and all(type(op) in OPERATORS for op in node.ops):
            values = [translate(value) for value in (node.left, *node.comparators)]
            comparisons = [[OPERATORS[type(op)], left, right]
                           for op, left, right in zip(node.ops, values[:-1], values[1:], strict=True)]
            return comparisons[0] if len(comparisons) == 1 else ["and", *comparisons]
        if isinstance(node, ast.IfExp):
            return ["ite", translate(node.test), translate(node.body), translate(node.orelse)]
        raise ValueError(f"Construção fora da gramática de rule: {type(node).__name__}")

    return translate(tree.body)


def expression_type(node, variables, path="rule"):
    if type(node) in (bool, int):
        return "Bool" if type(node) is bool else "Int"
    if isinstance(node, str):
        if node not in variables:
            raise ValueError(f"Variável não declarada em {path}: {node}")
        return variables[node]["type"]
    if not isinstance(node, list) or not node:
        raise ValueError(f"Expressão inválida em {path}.")
    operator, *operands = node
    if not isinstance(operator, str) or operator not in MIN_ARITY:
        raise ValueError(f"Operador inválido em {path}: {operator!r}")
    if len(operands) < MIN_ARITY[operator] or len(operands) != EXACT_ARITY.get(operator, len(operands)):
        required = (f"exatamente {EXACT_ARITY[operator]}" if operator in EXACT_ARITY
                    else f"pelo menos {MIN_ARITY[operator]}")
        raise ValueError(f"O operador {operator} em {path} exige {required} operando(s).")
    types = [expression_type(operand, variables, f"{path}[{index}]")
             for index, operand in enumerate(operands, 1)]
    distinct = set(types)
    if operator in BOOLEAN_OPERATORS and distinct == {"Bool"}:
        return "Bool"
    if operator == "ite" and types[0] == "Bool":
        if types[1] == types[2]:
            return types[1]
        if set(types[1:]) <= NUMERIC_TYPES:
            return "Real"
    if operator == "=" and distinct == {"Bool"}:
        return "Bool"
    if operator not in BOOLEAN_OPERATORS | {"ite"} and distinct <= NUMERIC_TYPES:
        if operator in COMPARISONS:
            return "Bool"
        return "Real" if operator == "/" or "Real" in distinct else "Int"
    raise ValueError(f"Tipos incompatíveis com {operator} em {path}: {', '.join(types)}.")


def normalize(program, compile_format):
    if not isinstance(program, dict) or not {"variables", "target", "rule"} <= program.keys():
        raise ValueError("A compilação deve conter variables, target e rule.")
    if not isinstance(program["target"], str) or not program["target"].strip():
        raise ValueError("target deve identificar a proposição testada.")
    variables = program["variables"]
    if not isinstance(variables, dict):
        raise ValueError("variables deve mapear nomes a objetos com type e meaning.")
    declarations = []
    for name, spec in variables.items():
        if not isinstance(name, str) or not rsi_policy.IDENTIFIER.fullmatch(name):
            raise ValueError(f"Nome de variável inválido: {name!r}")
        if not isinstance(spec, dict) or spec.get("type") not in ("Bool", "Int", "Real"):
            raise ValueError(f"Tipo inválido para {name}: use Bool, Int ou Real.")
        if not isinstance(spec.get("meaning"), str) or not spec["meaning"].strip():
            raise ValueError(f"Descrição factual ausente em variables.{name}.meaning.")
        declarations.append(f"(declare-const |{name}| {spec['type']})")
    rule = program["rule"]
    try:
        if compile_format == "pseudocode":
            rule = parse_pseudocode(rule, variables)
        if expression_type(rule, variables) != "Bool":
            raise ValueError("rule deve produzir um resultado booleano.")
        assertion = f"(assert {run.expression(rule, variables)})"
        run.z3.parse_smt2_string("\n".join([*declarations, assertion]))
    except RecursionError as exc:
        raise ValueError("A expressão em rule tem aninhamento excessivo.") from exc
    except run.z3.Z3Exception as exc:
        raise ValueError(f"Expressão booleana ou tipos inválidos em rule: {exc}") from exc
    return program | {"rule": rule}
