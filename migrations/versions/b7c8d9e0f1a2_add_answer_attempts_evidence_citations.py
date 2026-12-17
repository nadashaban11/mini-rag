"""add answer attempts, evidence, and citations

Revision ID: b7c8d9e0f1a2
Revises: a1b2c3d4e5f6
Create Date: 2026-12-17 00:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'b7c8d9e0f1a2'
down_revision: Union[str, Sequence[str], None] = 'a1b2c3d4e5f6'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        'answer_attempts',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('conversation_uuid', sa.Uuid(), nullable=False),
        sa.Column('user_message_uuid', sa.Uuid(), nullable=False),
        sa.Column('assistant_message_uuid', sa.Uuid(), nullable=True),
        sa.Column('status', sa.String(length=20), server_default='running', nullable=False),
        sa.Column('error_code', sa.String(length=64), nullable=True),
        sa.Column('citation_status', sa.String(length=20), server_default='pending', nullable=False),
        sa.Column('provider', sa.String(length=50), nullable=True),
        sa.Column('model_id', sa.String(length=200), nullable=True),
        sa.Column('prompt_version', sa.String(length=50), nullable=True),
        sa.Column('retrieval_version', sa.String(length=50), nullable=True),
        sa.Column('prompt_tokens', sa.Integer(), nullable=True),
        sa.Column('completion_tokens', sa.Integer(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('finished_at', sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('running', 'answered', 'refused', 'incomplete', 'failed')",
            name='ck_answer_attempts_status',
        ),
        sa.CheckConstraint(
            "citation_status IN ('pending', 'verified', 'failed')",
            name='ck_answer_attempts_citation_status',
        ),
        sa.ForeignKeyConstraint(['assistant_message_uuid'], ['messages.id'], ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['conversation_uuid'], ['conversations.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['user_message_uuid'], ['messages.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(
        op.f('ix_answer_attempts_conversation_uuid'),
        'answer_attempts',
        ['conversation_uuid'],
        unique=False,
    )
    op.create_index(
        op.f('ix_answer_attempts_user_message_uuid'),
        'answer_attempts',
        ['user_message_uuid'],
        unique=False,
    )
    op.create_table(
        'answer_attempt_evidence',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('attempt_uuid', sa.Uuid(), nullable=False),
        sa.Column('target_type', sa.String(length=20), server_default='chunk', nullable=False),
        sa.Column('chunk_uuid', sa.Uuid(), nullable=True),
        sa.Column('vector_rank', sa.Integer(), nullable=True),
        sa.Column('keyword_rank', sa.Integer(), nullable=True),
        sa.Column('rrf_score', sa.Float(), nullable=True),
        sa.Column('final_rank', sa.Integer(), nullable=False),
        sa.Column('selected_for_prompt', sa.Boolean(), server_default=sa.text('false'), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['attempt_uuid'], ['answer_attempts.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['chunk_uuid'], ['chunks.id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint(
            'attempt_uuid',
            'target_type',
            'chunk_uuid',
            name='uq_answer_attempt_evidence_target',
        ),
    )
    op.create_index(
        op.f('ix_answer_attempt_evidence_attempt_uuid'),
        'answer_attempt_evidence',
        ['attempt_uuid'],
        unique=False,
    )
    op.create_index(
        op.f('ix_answer_attempt_evidence_chunk_uuid'),
        'answer_attempt_evidence',
        ['chunk_uuid'],
        unique=False,
    )
    op.create_table(
        'answer_citations',
        sa.Column('id', sa.Uuid(), nullable=False),
        sa.Column('attempt_uuid', sa.Uuid(), nullable=False),
        sa.Column('chunk_uuid', sa.Uuid(), nullable=True),
        sa.Column('marker', sa.String(length=16), nullable=False),
        sa.Column('citation_order', sa.Integer(), nullable=False),
        sa.Column('chunk_text', sa.Text(), nullable=False),
        sa.Column('locator', sa.String(length=200), nullable=True),
        sa.Column('title', sa.String(length=500), nullable=True),
        sa.Column('url', sa.String(length=2000), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['attempt_uuid'], ['answer_attempts.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['chunk_uuid'], ['chunks.id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint(
            'attempt_uuid',
            'marker',
            name='uq_answer_citations_attempt_marker',
        ),
    )
    op.create_index(
        op.f('ix_answer_citations_attempt_uuid'),
        'answer_citations',
        ['attempt_uuid'],
        unique=False,
    )
    op.create_index(
        op.f('ix_answer_citations_chunk_uuid'),
        'answer_citations',
        ['chunk_uuid'],
        unique=False,
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f('ix_answer_citations_chunk_uuid'), table_name='answer_citations')
    op.drop_index(op.f('ix_answer_citations_attempt_uuid'), table_name='answer_citations')
    op.drop_table('answer_citations')
    op.drop_index(op.f('ix_answer_attempt_evidence_chunk_uuid'), table_name='answer_attempt_evidence')
    op.drop_index(op.f('ix_answer_attempt_evidence_attempt_uuid'), table_name='answer_attempt_evidence')
    op.drop_table('answer_attempt_evidence')
    op.drop_index(op.f('ix_answer_attempts_user_message_uuid'), table_name='answer_attempts')
    op.drop_index(op.f('ix_answer_attempts_conversation_uuid'), table_name='answer_attempts')
    op.drop_table('answer_attempts')
