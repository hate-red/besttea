"""Add current TMDB catalog features and per-profile film libraries."""
import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql as pg

revision = '91dc2b19cd2a'
down_revision = 'e83fb6c14a72'
branch_labels = None
depends_on = None


def _timestamps():
    return (
        sa.Column('created_at', sa.DateTime(), server_default=sa.func.now(), nullable=False),
        sa.Column('updated_at', sa.DateTime(), server_default=sa.func.now(), nullable=False),
    )


def upgrade() -> None:
    # Do not backfill TMDB IDs from possibly unrelated legacy source_ids.
    op.add_column('films', sa.Column('tmdb_id', sa.String(), nullable=True))
    op.create_unique_constraint('uq_films_tmdb_id', 'films', ['tmdb_id'])
    op.add_column('films', sa.Column('runtime', sa.Integer(), nullable=True))
    op.add_column('films', sa.Column('poster_path', sa.String(), nullable=True))
    op.alter_column('films', 'embedding', nullable=True)
    op.add_column('film_genres', sa.Column('catalog_managed', sa.Boolean(),
                                          server_default=sa.false(), nullable=False))

    op.create_table(
        'film_features',
        sa.Column('film_id', sa.Integer(), sa.ForeignKey('films.id', ondelete='CASCADE'),
                  primary_key=True, autoincrement=False),
        sa.Column('features', Vector(2411), nullable=False),
        sa.Column('cleaned', pg.JSONB(), nullable=False),
        sa.Column('weighted_numeric', pg.ARRAY(pg.DOUBLE_PRECISION()), nullable=False),
        sa.CheckConstraint('cardinality(weighted_numeric) = 6', name='ck_film_features_weighted_size'),
        *_timestamps(),
    )
    op.create_table(
        'profiles',
        sa.Column('id', sa.Uuid(), primary_key=True, server_default=sa.func.gen_random_uuid()),
        *_timestamps(),
    )
    op.create_table(
        'library_entries',
        sa.Column('profile_id', sa.Uuid(), sa.ForeignKey('profiles.id', ondelete='CASCADE'), primary_key=True),
        sa.Column('film_id', sa.Integer(), sa.ForeignKey('films.id', ondelete='CASCADE'), primary_key=True),
        sa.Column('status', sa.String(), nullable=False),
        sa.CheckConstraint("status IN ('to_watch', 'watched')", name='ck_library_entries_status'),
        sa.Column('created_at', sa.DateTime(), server_default=sa.func.now(), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )


def downgrade() -> None:
    # Fail before dropping anything if new films lack legacy embeddings. Never
    # delete films or manufacture embeddings merely to satisfy the old schema.
    op.alter_column('films', 'embedding', nullable=False)
    op.drop_table('library_entries')
    op.drop_table('profiles')
    op.drop_table('film_features')
    op.drop_column('film_genres', 'catalog_managed')
    op.drop_column('films', 'poster_path')
    op.drop_column('films', 'runtime')
    op.drop_constraint('uq_films_tmdb_id', 'films', type_='unique')
    op.drop_column('films', 'tmdb_id')
