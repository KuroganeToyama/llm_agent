"""Tool registry and execution."""


class ToolRegistry:
    """Registry of allowed tools with safety checks."""
    
    def __init__(self):
        self.tools = {
            "calculator": self.calculator,
            "unit_convert": self.unit_convert,
        }
    
    def get_tool_list(self) -> list[str]:
        """Get list of available tool names."""
        return list(self.tools.keys())
    
    def execute(self, tool_name: str, tool_args: dict) -> str:
        """Execute a tool with given arguments."""
        if tool_name not in self.tools:
            return f"Error: Tool '{tool_name}' not found in allowlist"
        
        try:
            return self.tools[tool_name](**tool_args)
        except Exception as e:
            return f"Error executing {tool_name}: {str(e)}"
    
    def calculator(self, expression: str) -> str:
        """
        Safe calculator tool.
        Evaluates simple mathematical expressions.
        """
        # Sanitize expression - only allow numbers, operators, and basic functions
        allowed_chars = set("0123456789+-*/().% ")
        if not all(c in allowed_chars for c in expression):
            return "Error: Expression contains invalid characters. Only numbers and +, -, *, /, (, ), % allowed."
        
        # Additional safety: prevent dangerous patterns
        if any(dangerous in expression.lower() for dangerous in ["__", "import", "exec", "eval"]):
            return "Error: Expression contains forbidden patterns."
        
        try:
            # Use eval with restricted globals/locals for basic math
            result = eval(expression, {"__builtins__": {}}, {})
            return str(result)
        except ZeroDivisionError:
            return "Error: Division by zero"
        except Exception as e:
            return f"Error: Invalid mathematical expression - {str(e)}"
    
    def unit_convert(self, value: float, from_unit: str, to_unit: str) -> str:
        """
        Simple unit converter for length and temperature.
        """
        # Length conversions (to meters as base)
        length_to_meters = {
            "m": 1.0,
            "meter": 1.0,
            "meters": 1.0,
            "km": 1000.0,
            "kilometer": 1000.0,
            "kilometers": 1000.0,
            "cm": 0.01,
            "centimeter": 0.01,
            "centimeters": 0.01,
            "mm": 0.001,
            "millimeter": 0.001,
            "millimeters": 0.001,
            "ft": 0.3048,
            "foot": 0.3048,
            "feet": 0.3048,
            "in": 0.0254,
            "inch": 0.0254,
            "inches": 0.0254,
            "mi": 1609.34,
            "mile": 1609.34,
            "miles": 1609.34,
        }
        
        from_unit = from_unit.lower()
        to_unit = to_unit.lower()
        
        # Temperature conversions (special case)
        if from_unit in ["c", "celsius", "f", "fahrenheit", "k", "kelvin"]:
            return self._convert_temperature(value, from_unit, to_unit)
        
        # Length conversions
        if from_unit in length_to_meters and to_unit in length_to_meters:
            # Convert to meters, then to target unit
            meters = value * length_to_meters[from_unit]
            result = meters / length_to_meters[to_unit]
            return f"{value} {from_unit} = {result:.4f} {to_unit}"
        
        return f"Error: Unsupported unit conversion from '{from_unit}' to '{to_unit}'"
    
    def _convert_temperature(self, value: float, from_unit: str, to_unit: str) -> str:
        """Convert temperature between Celsius, Fahrenheit, and Kelvin."""
        # Normalize unit names
        temp_map = {
            "c": "celsius", "celsius": "celsius",
            "f": "fahrenheit", "fahrenheit": "fahrenheit",
            "k": "kelvin", "kelvin": "kelvin"
        }
        
        from_unit = temp_map.get(from_unit.lower())
        to_unit = temp_map.get(to_unit.lower())
        
        if not from_unit or not to_unit:
            return "Error: Invalid temperature unit"
        
        # Convert to Celsius first
        if from_unit == "celsius":
            celsius = value
        elif from_unit == "fahrenheit":
            celsius = (value - 32) * 5/9
        elif from_unit == "kelvin":
            celsius = value - 273.15
        
        # Convert from Celsius to target
        if to_unit == "celsius":
            result = celsius
        elif to_unit == "fahrenheit":
            result = celsius * 9/5 + 32
        elif to_unit == "kelvin":
            result = celsius + 273.15
        
        return f"{value} {from_unit} = {result:.2f} {to_unit}"
