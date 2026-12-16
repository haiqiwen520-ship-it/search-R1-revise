"""Resolve wheel metadata with pip 24.0, leaving bulk downloads to the range downloader.

The preparation override exists only inside this planning process. Installed pip
files are not modified. A later normal pip install verifies the offline plan.
"""

import argparse
from pathlib import Path
import sys

from storage import configure_storage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = configure_storage(args.root)
    import pip
    if pip.__version__ != '24.0':
        parser.error('this metadata-only planner was prepared for pip 24.0')
    from pip._internal.cli.main import main as pip_main
    from pip._internal.operations.prepare import RequirementPreparer
    from pip._internal.utils.direct_url_helpers import direct_url_from_link
    from pip._internal.req.req_install import InstallRequirement
    original_prepare = RequirementPreparer.prepare_linked_requirement
    original_get_dist = InstallRequirement.get_dist

    def capture_metadata(self, req, *a, **kw):
        distribution = original_prepare(self, req, *a, **kw)
        req._tracecredit_planning_distribution = distribution
        return distribution

    def planning_distribution(self):
        distribution = getattr(self, '_tracecredit_planning_distribution', None)
        return distribution if distribution is not None else original_get_dist(self)

    RequirementPreparer.prepare_linked_requirement = capture_metadata
    InstallRequirement.get_dist = planning_distribution
    # The resolver already has PEP 658 metadata. Skip its final eager wheel
    # downloads for this dry run only. Normal offline installation is unpatched.
    def defer_wheel_downloads(self, reqs, **kwargs):
        for req in reqs:
            if req.download_info is None and req.link and req.link.is_wheel:
                req.download_info = direct_url_from_link(req.link)
    RequirementPreparer.prepare_linked_requirements_more = defer_wheel_downloads
    return pip_main(['install', '--dry-run', '--report', str(root / 'logs/install_plan.json'),
                     '--index-url', 'https://pypi.org/simple', '--only-binary=:all:',
                     '--find-links', str(root / 'cache/wheels'),
                     '-c', str(Path(__file__).with_name('constraints-baseline.txt')), '-r',
                     str(Path(__file__).with_name('requirements-baseline.txt'))])


if __name__ == '__main__':
    sys.exit(main())
