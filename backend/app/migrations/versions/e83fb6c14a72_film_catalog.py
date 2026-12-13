"""Preserve film source IDs and match column types to the catalog."""
from alembic import op
import sqlalchemy as sa


revision = 'e83fb6c14a72'
down_revision = 'a0c0d306f6e4'
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Legacy rows have generated IDs; do not guess their dataset IDs.
    op.add_column('films', sa.Column('source_id', sa.Integer(), nullable=True))
    op.create_unique_constraint('uq_films_source_id', 'films', ['source_id'])
    op.create_unique_constraint('uq_genres_name', 'genres', ['name'])
    # Reject fractional legacy values rather than rounding votes silently.
    op.alter_column('films', 'vote_count', type_=sa.Integer(),
                    postgresql_using='vote_count::text::integer')
    op.alter_column('films', 'overview', type_=sa.Text())
    op.alter_column('films', 'original_language', type_=sa.String(2))


def downgrade() -> None:
    op.alter_column('films', 'original_language', type_=sa.String())
    op.alter_column('films', 'overview', type_=sa.String())
    op.alter_column('films', 'vote_count', type_=sa.Float())
    op.drop_constraint('uq_genres_name', 'genres', type_='unique')
    op.drop_constraint('uq_films_source_id', 'films', type_='unique')
    op.drop_column('films', 'source_id')
