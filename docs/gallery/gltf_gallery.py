"""Interactive glTF gallery, exported by a sphinx-gallery scraper during the example run."""

import os
import shutil
from typing import Iterable, Callable
from pathlib import Path

from sphinx_gallery.py_source_parser import split_code_and_text_blocks

from easyfea import paths, Mesh, io
from easyfea.io._utils import _init_obj
from easyfea.simulations import load_simu

docs_dir = paths.dirname(__file__, 2)
examples_dir = paths.join(paths.dirname(docs_dir), "examples")
sg_examples_dir = paths.join(docs_dir, "examples")  # sphinx-gallery's gallery_dirs
model_viewer_dir = paths.join(docs_dir, "_static", "model-viewer")

# served at the html root by `html_extra_path`; survives `make clean`, like docs/examples
extra_dir = paths.join(docs_dir, "_cache", "html")
gallery_dir = paths.join(extra_dir, "gallery")
cache_model_viewer_dir = paths.join(extra_dir, "_static", "model-viewer")


class Item:
    def __init__(
        self,
        script: str,
        title: str,
        variables: list[str],
        function: Callable,
        kwargs: dict | None = None,
    ):
        if kwargs is None:
            kwargs = {}
        self._script = script
        self._title = title
        self._variables = variables
        self._function = function
        self._kwargs = kwargs
        self._outputFolder = paths.join(gallery_dir, script.replace(".py", ""))

    @property
    def html_file(self) -> str:
        return paths.join(self._outputFolder, f"{Path(self._outputFolder).stem}.html")

    def export(self, dict_globals: dict) -> None:
        if paths.exists(self._outputFolder):
            shutil.rmtree(self._outputFolder)

        self._function(self, dict_globals, self._variables, self._kwargs)

        if "results" in self._kwargs:
            default_result = self._kwargs["results"][0]
        else:
            default_result = None

        io.gltf.create_html(
            path=self._outputFolder,
            model_viewer_dir=cache_model_viewer_dir,
            default_result=default_result,
            allow_model_selector_button=True,
            allow_animation_button=True,
            allow_colorbar=True,
        )


def plot_mesh(
    item: Item, dict_globals: dict[str], variables: list[str], kwargs: dict
) -> str:
    mesh = dict_globals[variables[0]]
    io.gltf.save_mesh(mesh, folder=item._outputFolder, plot_mesh=True, **kwargs)


def plot_mesh_quality(
    item: Item, dict_globals: dict[str], variables: list[str], kwargs: dict
) -> str:
    mesh: Mesh = dict_globals[variables[0]]
    io.gltf.save_mesh(
        mesh,
        folder=item._outputFolder,
        list_nodes_values_n=[mesh.get_quality(at_nodes=True)],
        plot_mesh=True,
        cmap="viridis",
    )


def plot_simu(
    item: Item, dict_globals: dict[str], variables: list[str], kwargs: dict
) -> str:
    variable = dict_globals[variables[0]]

    if isinstance(variable, Iterable):
        simu = load_simu(variable[0])
    else:
        simu, mesh, _, _ = _init_obj(variable)

    if simu.num_iterations == 0:
        simu.save_iter()

    if "fps" not in kwargs.keys():
        kwargs["fps"] = 10

    if "num_samples" not in kwargs.keys():
        kwargs["num_samples"] = 20

    io.gltf.save_simu(simu, folder=item._outputFolder, **kwargs)


def plot_optim_topo(
    item: Item, dict_globals: dict[str], variables: list[str], kwargs
) -> str:

    mesh: Mesh = dict_globals[variables[0]]
    list_p_e = dict_globals[variables[1]]

    list_nodes_values_n = [mesh.get_node_values(p_e) for p_e in list_p_e]

    io.gltf.save_mesh(
        mesh,
        folder=item._outputFolder,
        list_nodes_values_n=list_nodes_values_n,
        cmap="binary",
        **kwargs,
    )


def plot_homog(
    item: Item, dict_globals: dict[str], variables: list[str], kwargs
) -> str:

    simu = dict_globals[variables[0]]

    N = simu.num_iterations + 1

    io.gltf.save_simu(
        simu,
        item._outputFolder,
        results=["displacement"],
        deform_factor=0.3,
        plot_mesh=True,
        num_samples=N,
        fps=1,
    )


use_mesh = {"plot_mesh": True}

list_item = [
    Item(
        "PhaseField/Shear.py",
        "Damage simulation for a plate subjected to shear.",
        ["simu"],
        plot_simu,
        {
            "results": ["damage", "Svm", "displacement"],
            "deform_factor": 2,
            **use_mesh,
        },
    ),
    Item(
        "PhaseField/CT.py",
        "Performs damage simulation on a CT specimen.",
        ["simu"],
        plot_simu,
        {
            "results": ["damage", "displacement"],
            "deform_factor": 2,
            **use_mesh,
        },
    ),
    Item(
        "WeakForms/TopologyOptimisation1.py",
        "An educational implementation of topology optimization.",
        ["mesh", "list_p_e"],
        plot_optim_topo,
    ),
    Item(
        "CardiacElastoDynamics/MonoVentricular.py",
        "Passive + active hyperelastic simulation of an ellipsoidal left-ventricle model.",
        ["simu"],
        plot_simu,
        {
            "results": ["displacement"],
            "deform_factor": 1,
            **use_mesh,
            "fps": 5,
        },
    ),
    Item(
        "Contact/Contact3.py",
        "Frictionless contact between a thin elastic arch strip and a rigid block.",
        ["simu"],
        plot_simu,
        {
            "results": ["displacement"],
            "deform_factor": 1,
            **use_mesh,
            "fps": 5,
        },
    ),
    Item(
        "LinearizedElasticity/Homog1.py",
        "Conduct homogenization using an example outlined in Computational Homogenization of Heterogeneous Materials with Finite Elements.",
        ["simu"],
        plot_homog,
    ),
    Item(
        "LinearizedElasticity/Homog4.py",
        "Conduct 3d homogenization on a simple RVE.",
        ["simu"],
        plot_homog,
    ),
    Item(
        "LinearizedElasticity/Homog5.py",
        "Conduct 3d homogenization on a periodic mesh generated with microgen",
        ["simu"],
        plot_homog,
    ),
    Item(
        "LinearizedElasticity/MeshOptim1.py",
        "Mesh optimization using the ZZ1 criterion for a bending bracket.",
        ["simu"],
        plot_simu,
        {
            "results": ["displacement", "Svm"],
            "deform_factor": 1500,
            **use_mesh,
            "fps": 5,
        },
    ),
    Item(
        "LinearizedElasticity/Elas4.py",
        "Plate with a hole subjected to uniform tensile loading.",
        ["simu"],
        plot_simu,
        {
            "results": ["displacement", "Svm"],
            **use_mesh,
            "deform_factor": 200,
        },
    ),
    Item(
        "LinearizedElasticity/Elas7.py",
        "Control lever for a molding machine used to blow plastic bottles.",
        ["simu"],
        plot_simu,
        {
            "results": ["Svm", "displacement"],
            **use_mesh,
            "deform_factor": 200,
            "fps": 6,
            "num_samples": 6,
        },
    ),
    Item(
        "LinearizedElasticity/Elas10.py",
        "Wave propagation.",
        ["simu"],
        plot_simu,
        {"results": ["displacement", "speed", "accel"]},
    ),
    Item(
        "Hyperelasticity/Hyperelas3.py",
        "A L shape part undergoing bending deformation.",
        ["simu"],
        plot_simu,
        {"results": ["displacement"], **use_mesh},
    ),
    Item(
        "Hyperelasticity/Hyperelas4.py",
        "A cantilever beam undergoing bending deformation in dynamic.",
        ["simu"],
        plot_simu,
        {"results": ["displacement"], **use_mesh},
    ),
    Item(
        "Meshes/Mesh5_2D.py",
        "Mesh of a 2D cracked part.",
        ["simu"],
        plot_simu,
        {"results": ["displacement"], **use_mesh},
    ),
    Item(
        "Meshes/Mesh5_3D.py",
        "Mesh of a 3D cracked part.",
        ["simu"],
        plot_simu,
        {"results": ["displacement"], **use_mesh},
    ),
    Item(
        "Thermal/Thermal2.py",
        "Transient thermal simulation.",
        ["simu"],
        plot_simu,
        {"results": ["thermal"], **use_mesh},
    ),
    Item("Meshes/Mesh6_3D.py", "Refined 3D mesh.", ["mesh"], plot_mesh),
    Item(
        "Meshes/Mesh8.py",
        "Meshing of a grooved 3D part with calculation of element quality.",
        ["mesh"],
        plot_mesh_quality,
    ),
    Item(
        "Meshes/Mesh10.py",
        "Simplified turbine mesh with data extraction in matlab.",
        ["mesh"],
        plot_mesh,
    ),
]

dict_item = {item._script: item for item in list_item}


class GLTFScraper:
    """Exports a gallery item's glTF from its example globals, after the last code block."""

    def __call__(self, block, block_vars, gallery_conf) -> str:
        src_file = block_vars["src_file"]
        script = Path(os.path.relpath(src_file, examples_dir)).as_posix()
        item = dict_item.get(script)
        if item is None:
            return ""
        _, blocks = split_code_and_text_blocks(src_file)
        last_block = [b for b in blocks if b.type == "code"][-1]
        if block.lineno == last_block.lineno:
            item.export(block_vars["example_globals"])
        return ""

    def __repr__(self):
        return "GLTFScraper"


def prepare() -> None:
    """Writes index.md, and forces sphinx-gallery to rerun any item whose export is missing."""

    shutil.copytree(model_viewer_dir, cache_model_viewer_dir, dirs_exist_ok=True)

    for item in list_item:
        md5_file = paths.join(sg_examples_dir, f"{item._script}.md5")
        if not paths.exists(item.html_file) and paths.exists(md5_file):
            os.remove(md5_file)

    write_index()


def write_index() -> None:
    index_file = paths.join(paths.dirname(__file__), "index.md", mkdir=True)

    content = """
    ```{eval-rst}
    :html_theme.sidebar_secondary.remove:
    ```

    # Gallery

    This page shows interactive scenes from simulations made with **EasyFEA**.

    For additional details, please refer to the comprehensive collection of {doc}`examples <../examples/index>`.

    ```{raw} html

    <script>document.body.classList.add('gallery');</script>

    <div class="gallery-grid">
"""

    for item in list_item:
        html_path = os.path.relpath(item.html_file, gallery_dir)
        script_path = os.path.relpath(
            paths.join(extra_dir, "examples", item._script.replace(".py", ".html")),
            gallery_dir,
        )
        content += f"""
        <div class="gallery-item">
            <iframe src="{html_path}"></iframe>
            <p><em><a href="{script_path}">{Path(script_path).stem}</a>: {item._title}</em></p>
        </div>
    """

    content += """

    </div>
    ```
"""

    io.gltf._write_file(index_file, content)
