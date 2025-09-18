from typing import Optional, Dict, List
from pydantic import BaseModel, Field
import copy
from ortools.sat.python import cp_model

# -------------------- Base Data -------------------- #
base_data = {
    "resource_limits": {
        "machine_hours": 200,
        "labor_hours": 150,
        "material_units": 100,
    },
    "products": ["ProductA", "ProductB", "ProductC", "ProductD", "ProductE"],
    "profit": {
        "ProductA": 30,
        "ProductB": 20,
        "ProductC": 25,
        "ProductD": 15,
        "ProductE": 10,
    },
}


# -------------------- Schema Definitions -------------------- #
class ProductionConfig(BaseModel):
    resource_limits: Optional[Dict[str, int]] = Field(
        default=None,
        description="Limits on resources such as machine hours, labor hours, material units",
    )
    prohibit_products: Optional[List[str]] = Field(
        default=None, description="List of products to prohibit from production"
    )
    profit: Optional[Dict[str, int]] = Field(
        default=None, description="Profit coefficients for specific products"
    )
    error: Optional[str] = Field(
        default=None,
        description="Error message if the input is out of scope or cannot be processed",
    )


class RouterOutput(BaseModel):
    destination: str = Field(
        description="The destination chain name: 'optimization_config', 'model_qa', 'optimization_results', or 'DEFAULT'"
    )
    next_inputs: str = Field(
        description="The input text to pass to the selected destination"
    )


# -------------------- Utility Functions -------------------- #
def apply_production_config(base_data: dict, config: ProductionConfig) -> dict:
    """Apply modifications from ProductionConfig to a copy of base_data."""
    modified_data = copy.deepcopy(base_data)

    if config.resource_limits:
        for key, value in config.resource_limits.items():
            if key in modified_data["resource_limits"]:
                modified_data["resource_limits"][key] = value

    if config.prohibit_products:
        modified_data["products"] = [
            p for p in modified_data["products"] if p not in config.prohibit_products
        ]

    if config.profit:
        for product, value in config.profit.items():
            if product in modified_data["profit"]:
                modified_data["profit"][product] = value

    return modified_data


def extract_solution(solver, variables, scenario_data, maximised_profit):
    """Extract decision variable values and compute resource usage and spare capacity."""
    quantities = {}
    produced_products = []
    for product, var in variables.items():
        qty = solver.Value(var)
        quantities[product] = qty
        if qty > 0:
            produced_products.append(product)

    # Calculate resource usage and spare capacity
    resource_usage = {"machine_hours": 0, "labor_hours": 0, "material_units": 0}
    resource_spare = {"machine_hours": 0, "labor_hours": 0, "material_units": 0}

    # Resource usage rates for each product
    machine_usage = {
        "ProductA": 5,
        "ProductB": 3,
        "ProductC": 4,
        "ProductD": 2,
        "ProductE": 1,
    }
    labor_usage = {
        "ProductA": 2,
        "ProductB": 2,
        "ProductC": 3,
        "ProductD": 2,
        "ProductE": 1,
    }
    material_usage = {
        "ProductA": 1,
        "ProductB": 2,
        "ProductC": 2,
        "ProductD": 1,
        "ProductE": 1,
    }

    usage_maps = {
        "machine_hours": machine_usage,
        "labor_hours": labor_usage,
        "material_units": material_usage,
    }

    for resource in resource_usage.keys():
        total_used = 0
        for product in scenario_data["products"]:
            if product in usage_maps[resource]:
                usage_per_unit = usage_maps[resource][product]
                total_used += usage_per_unit * quantities[product]
        resource_usage[resource] = total_used
        resource_spare[resource] = (
            scenario_data["resource_limits"][resource] - total_used
        )

    return {
        "produced_products": produced_products,
        "quantities": quantities,
        "resource_usage": resource_usage,
        "resource_spare": resource_spare,
        "maximised_profit": maximised_profit,
    }


def build_and_solve_model(scenario_data: dict):
    """Build and solve the optimization model based on scenario_data."""
    model = cp_model.CpModel()

    # Decision variables
    prod_vars = {}
    for product in scenario_data["products"]:
        prod_vars[product] = model.NewIntVar(0, 1000, f"prod_{product}")

    # Objective: maximize total profit
    model.Maximize(
        sum(
            scenario_data["profit"][p] * prod_vars[p] for p in scenario_data["products"]
        )
    )

    # Resource usage rates
    machine_usage = {
        "ProductA": 5,
        "ProductB": 3,
        "ProductC": 4,
        "ProductD": 2,
        "ProductE": 1,
    }
    labor_usage = {
        "ProductA": 2,
        "ProductB": 2,
        "ProductC": 3,
        "ProductD": 2,
        "ProductE": 1,
    }
    material_usage = {
        "ProductA": 1,
        "ProductB": 2,
        "ProductC": 2,
        "ProductD": 1,
        "ProductE": 1,
    }

    # Constraints
    model.Add(
        sum(machine_usage[p] * prod_vars[p] for p in scenario_data["products"])
        <= scenario_data["resource_limits"]["machine_hours"]
    )
    model.Add(
        sum(labor_usage[p] * prod_vars[p] for p in scenario_data["products"])
        <= scenario_data["resource_limits"]["labor_hours"]
    )
    model.Add(
        sum(material_usage[p] * prod_vars[p] for p in scenario_data["products"])
        <= scenario_data["resource_limits"]["material_units"]
    )

    # Solve
    solver = cp_model.CpSolver()
    status = solver.Solve(model)
    maximised_profit = solver.ObjectiveValue()

    if status in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
        results = extract_solution(solver, prod_vars, scenario_data, maximised_profit)
        return results
    else:
        return {"status": "No feasible solution found"}
