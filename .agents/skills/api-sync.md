---
name: api-sync
description: Validates that React TypeScript interfaces match FastAPI Pydantic models.
---
# API Sync Instructions
When writing or modifying API routes:
1. You must define strict Pydantic `BaseModel` schemas in `backend/api/schemas.py`.
2. Immediately after updating a Pydantic schema, you MUST update the corresponding TypeScript `interface` in `frontend/src/types/api.ts`.
3. Verify that the React components (like the XAI Heatmap Viewer) are reading from the correct JSON keys as defined in the MAGNUM_OPUS_SPEC.md contracts.