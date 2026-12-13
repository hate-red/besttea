"""Persist one ordered recommendation feed per browser profile."""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision = 'bded2fc8308a'
down_revision = '91dc2b19cd2a'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'recommendation_feeds',
        sa.Column('profile_id', sa.Uuid(), sa.ForeignKey('profiles.id', ondelete='CASCADE'), primary_key=True),
        sa.Column('version', sa.Uuid(), nullable=False, unique=True),
        sa.Column('film_ids', pg.ARRAY(sa.Integer()), nullable=False),
        sa.Column('created_at', sa.DateTime(), server_default=sa.func.now(), nullable=False),
        sa.Column('updated_at', sa.DateTime(), server_default=sa.func.now(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table('recommendation_feeds')
