from setuptools import setup, find_packages

version_file = 'data_closing/version.py'

def get_version():
    with open(version_file, 'r') as f:
        exec(compile(f.read(), version_file, 'exec'))
    return locals()['__version__']

# Read the README file for the long description
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

def parse_requirements(fname='requirements.txt', with_version=True):
    """Parse the package dependencies listed in a requirements file but strips
    specific versioning information.

    Args:
        fname (str): path to requirements file
        with_version (bool, default=False): if True include version specs

    Returns:
        List[str]: list of requirements items

    CommandLine:
        python -c "import setup; print(setup.parse_requirements())"
    """
    import re
    import sys
    from os.path import exists
    require_fpath = fname

setup(
    name="data_closing",  # The project name
    version=get_version(),  # The version of the package
    description="Streamax AEB Data Closing ToolBox.",
    long_description=long_description,  # Using the README file as the long description
    long_description_content_type="text/markdown",  # The content type of the long description
    url="http://192.168.80.89/rm_ai_group5/data_closing",  # URL for the project homepage or repository
    author="DataClosing Contributors",  # Author of the project
    author_email="streamax@stramax.com",  # Author's email address
    license="MIT",  # License under which the project is released

    # Specify the packages to include
    packages=find_packages(include=['data_closing', 'config']),  # Automatically find all packages under 'data_closing'

    # Dependencies required by the package
    install_requires=parse_requirements('requirements/runtime.txt'),

    # Additional data to include in the package
    include_package_data=True,
    # package_data={
    #     "data_closing": ["config/*.txt", "data/*.json"],  # Include non-code files such as data or configuration files
    # },

    # Classifiers to define the project’s audience and environment
    classifiers=[
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules"
    ],

    # Keywords for the project
    keywords="data_closing, toolbox",

    # Python version requirement
    python_requires=">=3.8",

    # Console entry points (if applicable)
    entry_points={
        "console_scripts": [
            "cvdata_closing=data_closing.main:main_function",  # Example: allows running `cvdata_closing` from the command line
        ],
    },

    # Project URLs for additional information
    project_urls={
        "Bug Tracker": "http://192.168.80.89/rm_ai_group5/data_closing/issues",
        "Source": "http://192.168.80.89/rm_ai_group5/data_closing",
    },
)
