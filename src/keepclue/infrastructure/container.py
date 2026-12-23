"""Composition root: the wired object graph, typed against interfaces."""
from __future__ import annotations

from dataclasses import dataclass

from keepclue.application.ports.embedder import TextEmbedder
from keepclue.application.ports.embedding_queue import EmbeddingQueue
from keepclue.application.ports.embedding_scheduler import EmbeddingScheduler
from keepclue.application.ports.memory_repository import MemoryRepository
from keepclue.application.ports.project_repository import ProjectRepository
from keepclue.application.use_cases.interfaces.browse_memory import BrowseMemoryUseCase
from keepclue.application.use_cases.interfaces.create_project import CreateProjectUseCase
from keepclue.application.use_cases.interfaces.delete_memory import DeleteMemoryUseCase
from keepclue.application.use_cases.interfaces.delete_project import DeleteProjectUseCase
from keepclue.application.use_cases.interfaces.get_memory import GetMemoryUseCase
from keepclue.application.use_cases.interfaces.list_projects import ListProjectsUseCase
from keepclue.application.use_cases.interfaces.recall_project import RecallProjectUseCase
from keepclue.application.use_cases.interfaces.remember_memory import RememberMemoryUseCase
from keepclue.application.use_cases.interfaces.search_memory import SearchMemoryUseCase
from keepclue.application.use_cases.interfaces.update_project import UpdateProjectUseCase
from keepclue.infrastructure.config import Config


@dataclass
class Container:
    config: Config
    embedder: TextEmbedder
    repository: MemoryRepository
    embedding_queue: EmbeddingQueue  # same store object, the deferred-embedding facet
    projects: ProjectRepository
    scheduler: EmbeddingScheduler
    remember: RememberMemoryUseCase
    search: SearchMemoryUseCase
    browse: BrowseMemoryUseCase
    get: GetMemoryUseCase
    recall: RecallProjectUseCase
    delete: DeleteMemoryUseCase
    create_project: CreateProjectUseCase
    delete_project: DeleteProjectUseCase
    update_project: UpdateProjectUseCase
    list_projects: ListProjectsUseCase
