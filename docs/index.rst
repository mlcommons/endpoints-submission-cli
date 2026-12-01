endpoints-submission-cli
========================

Python API reference for the ``endpoints-submission-cli`` package. It holds three
packages: ``endpoints_submission_cli`` (the CLI and its PRISM API client),
``submission_checker`` (the rules §9.1 automated checks) and ``submission_reviewer``
(hints for the §9.2 manual review). Usage docs are the Markdown files under
``docs/endpoints-cli/``.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   api

Quickstart
----------

Install::

   pip install endpoints-submission-cli

Check a submission directory::

   endpoints-submission-cli check-submission /path/to/<organization>/<submission_id>

Build these docs (as CI does)::

   uv sync --extra docs
   uv run sphinx-build -W docs docs/_build/html

Indices and tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
