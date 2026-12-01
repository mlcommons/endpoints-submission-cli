API Reference
=============

endpoints_submission_cli
------------------------

API client
~~~~~~~~~~

.. automodule:: endpoints_submission_cli.runs.api
   :members:

.. automodule:: endpoints_submission_cli.submissions.api
   :members:
   :exclude-members: add_run_to_submission

Run folder and bundle
~~~~~~~~~~~~~~~~~~~~~

.. The module docstrings of runs.parser and submissions.builder hold layout
   diagrams that are not valid reStructuredText (sphinx-build -W fails on them),
   so their public names are listed one by one.

.. autofunction:: endpoints_submission_cli.runs.parser.parse_run_folder

.. autofunction:: endpoints_submission_cli.runs.parser.build_archive

.. autodata:: endpoints_submission_cli.submissions.builder.PENDING_SUBMISSION_ID

.. autofunction:: endpoints_submission_cli.submissions.builder.build_submission_folder

.. autofunction:: endpoints_submission_cli.submissions.builder.set_submission_id

.. autofunction:: endpoints_submission_cli.submissions.builder.create_bundle_archive

.. autofunction:: endpoints_submission_cli.submissions.builder.extract_archive

Exceptions
~~~~~~~~~~

.. automodule:: endpoints_submission_cli.exceptions
   :members:

submission_checker
------------------

Checker
~~~~~~~

.. automodule:: submission_checker.checker
   :members:

File models
~~~~~~~~~~~

.. automodule:: submission_checker.models.file.system
   :members:

.. automodule:: submission_checker.models.file.point_config
   :members:

.. automodule:: submission_checker.models.file.point_summary
   :members:

.. automodule:: submission_checker.models.file.accuracy
   :members:

Aggregate models
~~~~~~~~~~~~~~~~

.. automodule:: submission_checker.models.aggregate.point_result
   :members:

.. automodule:: submission_checker.models.aggregate.context
   :members:

Supporting types
~~~~~~~~~~~~~~~~

.. automodule:: submission_checker.models.regions
   :members:

.. automodule:: submission_checker.models.results
   :members:

submission_reviewer
-------------------

.. automodule:: submission_reviewer.runner
   :members:

.. automodule:: submission_reviewer.findings
   :members:

.. automodule:: submission_reviewer.thresholds
   :members:
