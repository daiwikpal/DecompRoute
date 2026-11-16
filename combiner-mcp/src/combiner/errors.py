"""Typed errors used to return actionable workflow rejections."""


class IncompleteWorkflowError(ValueError):
    """Raised when an incomplete Executor workflow is not explicitly allowed."""

    def __init__(
        self,
        workflow_status: str,
        incomplete_task_ids: list[str] | None = None,
    ) -> None:
        self.workflow_status = workflow_status
        self.incomplete_task_ids = list(incomplete_task_ids or [])
        if workflow_status != "succeeded":
            message = f"Executor workflow status is '{workflow_status}', not 'succeeded'."
        else:
            message = "Executor reported 'succeeded' but planned task results are incomplete."
        if self.incomplete_task_ids:
            message += f" Incomplete task IDs: {', '.join(self.incomplete_task_ids)}."
        super().__init__(
            message + " Pass allow_partial=True to synthesize the available portion."
        )


class NoUsableSubtaskOutputsError(ValueError):
    """Raised when no executed subtask contains a result to synthesize."""

    def __init__(self, unexecuted_task_ids: list[str] | None = None) -> None:
        self.unexecuted_task_ids = list(unexecuted_task_ids or [])
        super().__init__(
            "No executed subtask outputs are available to synthesize. "
            "The workflow may contain only pending, skipped, or unexecuted tasks."
        )
