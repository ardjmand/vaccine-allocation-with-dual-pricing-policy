"""
Experiments of the article (revision 1).

Run every module from ``code/`` as ``python -m revision1.<module>``:

- ``launcher``  runs the job queue (training and evaluation), resumes after any
                interruption, limits the load, and watches the GPU temperature;
- ``jobs``      defines the job queue (training arms and evaluations);
- ``validate``  evaluates every checkpoint of a run on the validation set V.

Heavy run outputs go to ``RUNS_ROOT`` (``runs/`` next to ``code/`` by default; see ``settings``).
"""
