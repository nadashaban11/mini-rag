from collections.abc import AsyncIterator

from fastapi import Depends, Request
from mini_rag.llm.interface import LLMInterface
from mini_rag.services.project_service import ProjectService
from sqlalchemy.ext.asyncio import AsyncSession

from mini_rag.core.config import Settings, get_settings
from mini_rag.repositories import (
    ChunkRepository,
    ProjectRepository,
    ResourceRepository,
)
from mini_rag.services.chat_service import ChatService
from mini_rag.services.compaction import CompactionService
from mini_rag.services.embedding_service import EmbeddingService
from mini_rag.services.file_service import FileService
from mini_rag.services.history_service import ConversationHistoryService
from mini_rag.services.process_service import ProcessService
from mini_rag.services.resource_service import ResourceService


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise

def get_generation_llm(request: Request) -> LLMInterface:
    return request.app.state.generation_llm


def get_embedding_llm(request: Request) -> LLMInterface:
    return request.app.state.embedding_llm

def get_file_service(
    settings: Settings = Depends(get_settings),
) -> FileService:
    return FileService(settings)

def get_project_repository(
    session: AsyncSession = Depends(get_session),
) -> ProjectRepository:
    return ProjectRepository(session)

def get_resource_repository(
    session: AsyncSession = Depends(get_session),
) -> ResourceRepository:
    return ResourceRepository(session)

def get_chunk_repository(
    session: AsyncSession = Depends(get_session),
) -> ChunkRepository:
    return ChunkRepository(session)

def get_resource_service(
    file_service: FileService = Depends(get_file_service),
    project_repo: ProjectRepository = Depends(get_project_repository),
    resource_repo: ResourceRepository = Depends(get_resource_repository),
) -> ResourceService:
    return ResourceService(file_service, project_repo, resource_repo)

def get_project_service(
    file_service: FileService = Depends(get_file_service),
    project_repo: ProjectRepository = Depends(get_project_repository),
) -> ProjectService:
    return ProjectService(file_service, project_repo)


def get_embedding_service(
    embedding_llm: LLMInterface = Depends(get_embedding_llm),
    settings: Settings = Depends(get_settings),
) -> EmbeddingService:
    return EmbeddingService(
        embedding_llm,
        batch_size=settings.EMBEDDING_BATCH_SIZE,
        embedding_size=settings.EMBEDDING_SIZE,
    )

def get_process_service(
    file_service: FileService = Depends(get_file_service),
    resource_service: ResourceService = Depends(get_resource_service),
    chunk_repo: ChunkRepository = Depends(get_chunk_repository),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
) -> ProcessService:
    return ProcessService(
        file_service, resource_service, chunk_repo, embedding_service
    )


def get_compaction_service(
    request: Request,
    generation_llm: LLMInterface = Depends(get_generation_llm),
    settings: Settings = Depends(get_settings),
) -> CompactionService:
    return CompactionService(
        session_factory=request.app.state.session_factory,
        generation_llm=generation_llm,
        settings=settings,
    )


def get_chat_service(
    request: Request,
    generation_llm: LLMInterface = Depends(get_generation_llm),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    compaction_service: CompactionService = Depends(get_compaction_service),
    file_service: FileService = Depends(get_file_service),
    settings: Settings = Depends(get_settings),
) -> ChatService:
    return ChatService(
        session_factory=request.app.state.session_factory,
        generation_llm=generation_llm,
        embedding_service=embedding_service,
        compaction_service=compaction_service,
        file_service=file_service,
        settings=settings,
    )


def get_history_service(
    request: Request,
    file_service: FileService = Depends(get_file_service),
) -> ConversationHistoryService:
    return ConversationHistoryService(
        session_factory=request.app.state.session_factory,
        file_service=file_service,
    )