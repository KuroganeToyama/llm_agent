"""Structured output schemas for validation."""
from pydantic import BaseModel, Field
from typing import Optional


class TaskItem(BaseModel):
    """Schema for a single task/action item."""
    description: str
    priority: Optional[str] = None
    deadline: Optional[str] = None


class TaskList(BaseModel):
    """Schema for a list of tasks."""
    tasks: list[TaskItem]


class ContactInfo(BaseModel):
    """Schema for contact information extraction."""
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    address: Optional[str] = None


# Registry of available schemas
SCHEMA_REGISTRY = {
    "task_list": TaskList,
    "contact_info": ContactInfo,
}


def get_schema(schema_name: str) -> Optional[type[BaseModel]]:
    """Get a schema by name from the registry."""
    return SCHEMA_REGISTRY.get(schema_name)


def get_schema_description(schema_name: str) -> str:
    """Get a human-readable description of a schema."""
    descriptions = {
        "task_list": "A list of tasks with description, optional priority, and optional deadline",
        "contact_info": "Contact information with name, email, phone, and address fields",
    }
    return descriptions.get(schema_name, "Unknown schema")
