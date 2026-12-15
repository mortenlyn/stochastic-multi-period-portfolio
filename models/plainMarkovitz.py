from evaluation.config import MAX_SHARE
import pyomo.environ as pyo

# single-period Markowitz model on expected returns
model = pyo.AbstractModel()
# parameters
model.N = pyo.Param(within=pyo.NonNegativeIntegers)  # number of Stocks
model.lambda_risk = pyo.Param(within=pyo.NonNegativeReals)  # scaling variance
# index sets
model.I = pyo.RangeSet(1, model.N)  # I={1,...,N}

# parameters
model.c = pyo.Param(model.I)  # transaction costs
model.R = pyo.Param(
    model.I
)  # expected return of each asset
model.Sigma = pyo.Param(
    model.I, model.I
)  # covariance matrix
model.initialw = pyo.Param(
    model.I
)  # holdings before the trade

# variables
model.w0 = pyo.Var(model.I, domain=pyo.NonNegativeReals)  # holdings after the trade
model.Deltaw0 = pyo.Var(
    model.I, domain=pyo.Reals
)  # trade
model.y0Pos = pyo.Var(model.I, domain=pyo.NonNegativeReals)
model.y0Neg = pyo.Var(model.I, domain=pyo.NonNegativeReals)
# impact cost: the trade pays impact*Deltaw^2 on top of c*|Deltaw|. Like the proportional cost it is in the budget
# only, not in the objective: classic Markowitz trades as if trading were free
model.impact0 = pyo.Param(model.I, within=pyo.NonNegativeReals, default=0)
model.Impacted0 = pyo.Set(within=model.I, initialize=lambda m: [i for i in m.I if pyo.value(m.impact0[i])])
model.z0 = pyo.Var(model.Impacted0, domain=pyo.NonNegativeReals)  # z >= Deltaw^2
model.impactSquare0 = pyo.Constraint(model.Impacted0, rule=lambda m, i: m.z0[i] >= m.Deltaw0[i] ** 2)


# objective: expected return - lambda * variance
def obj_expression(m):
    total_exp = sum(m.R[i] * m.w0[i] for i in m.I)

    total_var = sum(sum(m.w0[i] * m.Sigma[i, j] * m.w0[j] for j in m.I) for i in m.I)

    return total_exp - (m.lambda_risk) * total_var


model.OBJ = pyo.Objective(rule=obj_expression, sense=pyo.maximize)


# define constraints
def w0_reinvest(m, i):
    return m.w0[i] == m.initialw[i] + m.Deltaw0[i]


model.w0reinvestConstraint = pyo.Constraint(model.I, rule=w0_reinvest)


def w0_constraint_rule(m):  # all money is invested
    impact = [m.impact0[i] * m.z0[i] for i in m.Impacted0]
    if all(m.initialw[i] == 0 for i in m.I):  # sum_i (1+c_i)*w0_i =1
        spent = sum((1 + m.c[i]) * m.Deltaw0[i] for i in m.I) - 1
    else:
        transaction = sum(
            m.c[i] * (m.y0Pos[i] + m.y0Neg[i]) for i in m.I
        )  # sum_i Deltaw_i + sum_i c_i*(y0Pos_i + y0Neg_i) = 0
        spent = sum(m.Deltaw0[i] for i in m.I) + transaction
    # with impact the row is an inequality (z >= Deltaw^2 is convex); the engine moves a solver residual to the
    # risk-free asset
    return spent + sum(impact) <= 0 if impact else spent == 0


model.w0Constraint = pyo.Constraint(rule=w0_constraint_rule)


# define y0+, y0-
def split_Deltaw0_rule(m, i):  # deltaw = y0Pos - y0Neg
    if not all(m.initialw[i] == 0 for i in m.I):
        return m.Deltaw0[i] == m.y0Pos[i] - m.y0Neg[i]
    else:
        return m.y0Pos[i] == m.Deltaw0[i]


model.splitDeltaw0InYConstraint = pyo.Constraint(model.I, rule=split_Deltaw0_rule)


# dropped with impact and a risk-free asset (markowitz_trade): a wash trade's costs come out of the risk-free holding
# and lose its return, so it cannot pay
model.sos_split = pyo.Param(within=pyo.Boolean, default=True)


def sosY0_rule(m, i):  # only one of y0Pos and y0Neg can be non-zero
    return [m.y0Pos[i], m.y0Neg[i]] if pyo.value(m.sos_split) else pyo.SOSConstraint.Skip


model.sosY0Constraint = pyo.SOSConstraint(model.I, rule=sosY0_rule, sos=1)


# position cap after the trade, per asset so that a risk-free asset can be exempt (max_share = 1)
model.max_share = pyo.Param(model.I, within=pyo.PercentFraction, default=MAX_SHARE)


def cap_w0_rule(m, i):
    return m.w0[i] <= m.max_share[i] * sum(m.w0[j] for j in m.I)


model.capW0Constraint = pyo.Constraint(model.I, rule=cap_w0_rule)
