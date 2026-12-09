# Copyright (C) 2021-2024 Université Gustave Eiffel.
# Copyright (C) 2025-2026 Université Gustave Eiffel, INRIA.
# This file is part of the EasyFEA project.
# EasyFEA is distributed under the terms of the GNU General Public License v3, see LICENSE.txt and CREDITS.md for more information.

"""DIC analysis module"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import SuperLU, splu
import pickle

# utilities
from ..utilities import Tic, paths, terminal, _types
from ..utilities._observers import Observable, _IObserver
from ..utilities._requires import create_requires_decorator, _is_available

# fem
from ..fem import Mesh, BoundaryCondition, FeArray, MatrixType

CAN_USE_CV2 = _is_available("cv2")
requires_cv2 = create_requires_decorator("cv2", libraries=["opencv-python"])


class DIC(_IObserver):
    """Digital Image Correlation (DIC) analysis.

    Measures a displacement field by correlating a deformed image against a reference image over a finite-element mesh, minimising the gray-level residual (global/FE-DIC). It reuses the same mesh and quadrature-point integration machinery as the forward simulations, but solves a correlation problem rather than a mechanical one.
    """

    def __init__(
        self,
        mesh: Mesh,
        img_ref: _types.FloatArray,
        lr: float = 0.0,
        verbosity: bool = False,
    ):
        """Creates a DIC analysis.

        Parameters
        ----------
        mesh : Mesh
            pixel-based mesh used for dic.
        img_ref : _types.FloatArray
            reference image (f)
        lr : float | int, optional
            regularization length, by default 0.0
        verbosity : bool, optional
            can write in the terminal, by default False

        Returns
        -------
        DIC
            DIC object
        """

        # mesh
        assert mesh.dim == 2, "Must be a 2D mesh."
        if mesh.is_partitioned:
            raise ValueError(
                "DIC is serial: correlate on a mesh the ranks do not share, made with EASYFEA_MPI=off."
            )
        mesh._add_observer(self)
        self.__mesh = mesh

        self._verbosity: bool = verbosity

        # images
        self._img_ref = img_ref
        # Updating self._img_ref will automatically update the roi and

        # regul
        self._lr = lr
        # Updating self._lr will automatically update the matrices
        # That's why we can comment on the following line
        # self.Compute_L_M(img_ref)

    # mesh properties

    @property
    def mesh(self) -> Mesh:
        """pixel-based mesh used for dic."""
        return self.__mesh

    @property
    def ldic(self) -> float:
        """8 * mean(meshSize) (see Get_ldic())"""
        return self._get_ldic()

    def get_scaled_mesh(self, scale: float = 1.0) -> Mesh:
        assert scale != 0.0
        mesh_c = self.__mesh.copy()
        [mesh_c._remove_observer(observer) for observer in mesh_c.observers.copy()]
        mesh_c.coord = mesh_c.coord * scale
        return mesh_c

    # image properties

    @property
    def _img_ref(self) -> _types.FloatArray:
        """reference image (f)

        WARNING
        -------
        Updating _img_ref will automatically update the roi, initialize the shape functions and construct the laplacian operator!
        """
        return self.__img_ref.copy()

    @_img_ref.setter
    def _img_ref(self, img: np.ndarray):
        # images
        assert isinstance(img, np.ndarray), "Must be a numpy array."
        self.__img_ref = img

        # initialize ROI and shape functions and shape function derivatives
        self.__init__roi()
        self.__init_phi_op_lap()

    @property
    def shape(self) -> tuple[int, int]:
        """reference image shape"""
        return self._img_ref.shape  # type: ignore [return-value]

    # regularization properties

    @property
    def _lr(self) -> float:
        """regularization length"""
        return self.__lr

    @_lr.setter
    def _lr(self, value: float) -> None:
        """
        WARNING
        -------
        Changing this parameter will automatically update the matrices with the _compute_l_m() function!
        """
        assert value >= 0.0, "lr must be >= 0.0"
        self.__lr = value
        self._compute_l_m(self._img_ref)

    @property
    def alpha(self) -> float:
        return (self._lr / self.ldic) ** 2

    def _update(self, observable: Observable, event: str) -> None:
        if isinstance(observable, Mesh):
            raise Exception(
                "The current implementation does not allow you to make any modifications to the mesh."
            )
        else:
            terminal.print_error("Notification not yet implemented")

    # core functions

    @staticmethod
    def _get_coords(img: np.ndarray) -> _types.IntArray:

        assert isinstance(img, np.ndarray)

        x_p = np.arange(img.shape[1]).reshape((1, -1)).repeat(img.shape[0], 0).ravel()
        y_p = np.arange(img.shape[0]).reshape((-1, 1)).repeat(img.shape[1]).ravel()

        coords = np.zeros((x_p.shape[0], 3), dtype=int)
        coords[:, 0] = x_p
        coords[:, 1] = y_p

        return coords

    def __init__roi(self) -> None:
        """Initializes the Region of Interest (ROI)"""

        tic = Tic()

        img_ref = self._img_ref
        mesh = self.__mesh

        # get pixels' coordinates
        coord_pixel = self._get_coords(img_ref)

        # pixels used in elements, each in a single element, with their coordinates
        # an element holds its pixels on [min, max) along each axis
        group_elem = mesh.group_elem
        max_e = np.ceil(mesh.coord[group_elem.connect].max(1))  # (ne, 3)
        element_n, coord_pixel_in_elem = group_elem._get_containing_elements(
            coord_pixel,
            keep=lambda pixels_p, elements_p: (
                coord_pixel[pixels_p, :2] < max_e[elements_p, :2]
            ).all(1),
        )  # (Npixel,), (Npixel, 2)

        # group the pixels by element
        pixels = np.flatnonzero(element_n >= 0)
        order = pixels[np.argsort(element_n[pixels], kind="stable")]
        start_e = np.searchsorted(element_n[order], np.arange(mesh.num_elements + 1))
        connect_pixel = np.empty(mesh.num_elements, dtype=object)  # (ne, ?)
        for e in range(mesh.num_elements):
            connect_pixel[e] = order[start_e[e] : start_e[e + 1]]

        self.__connect_pixel = connect_pixel
        """connectivity matrix linking the pixels used for each element."""
        self.__coord_pixel_in_elem: _types.FloatArray = coord_pixel_in_elem  # type: ignore
        """pixel coordinates in the reference element (xi, eta)."""

        # create roi (as a vector)
        roi = np.zeros(coord_pixel.shape[0], dtype=int)
        roi[pixels] = 1
        self.__roi = np.asarray(roi == 1, dtype=bool)

        tic.tac("DIC", "ROI", self._verbosity)

    @property
    def roi(self) -> _types.IntArray:
        """roi as a vector."""
        return self.__roi.copy()

    @property
    def roi_matrix(self) -> _types.IntArray:
        """roi as a matrix."""
        return self.roi.reshape(self.shape)

    def __init_phi_op_lap(self) -> None:
        """Initializes shape functions and the Laplacian operator."""

        mesh = self.__mesh
        group_elem = mesh.group_elem
        ne = group_elem.num_elements
        npe = group_elem.num_nodes_per_element

        connect_pixel = self.__connect_pixel
        coord_in_elem = self.__coord_pixel_in_elem
        Ntild = group_elem._get_shape_functions()

        # ----------------------------------------------
        # Build the shape function matrix for pixels (N)
        # ----------------------------------------------
        list_rows_x: list[_types.IntArray] = []
        list_columns: list[_types.IntArray] = []
        list_values: list[_types.FloatArray] = []

        # Evaluate shape functions for each pixels' coordinates
        x_p, y_p = coord_in_elem[:, 0], coord_in_elem[:, 1]
        phi_n_pixels = np.array(
            [np.reshape([Ntild[n, 0](x_p, y_p)], -1) for n in range(npe)]
        )

        tic = Tic()

        # Possible without the loop?
        # No, it is not possible without the loop because connect_pixel doesn't have the same number of columns in each row.
        # In addition, if you remove it, you'll have to make several list comprehension.
        for e in range(ne):
            # Get the nodes and pixels used by the element
            nodes = group_elem.connect[e]
            pixels = np.asarray(connect_pixel[e], dtype=int)
            # Retrieve evaluated functions
            phi = phi_n_pixels[:, pixels]

            # line construction
            rows_x = (
                BoundaryCondition.get_dofs_nodes(["x", "y"], nodes, ["x"])
                .reshape(-1, 1)
                .repeat(pixels.size)
            )
            # get columns in which for placing values
            columns = pixels.reshape(1, -1).repeat(npe, 0).ravel()

            list_rows_x.append(rows_x)
            list_columns.append(columns)
            list_values.append(phi.ravel())

        # concatenate values
        rows_x = np.concatenate(list_rows_x, dtype=int)
        rows_y = rows_x + 1
        columns = np.concatenate(list_columns, dtype=int)
        values = np.concatenate(list_values, dtype=float)

        dim = 2
        num_dofs = group_elem.num_nodes * dim
        num_pixels = coord_in_elem.shape[0]

        self._N_x = sparse.csr_matrix(
            (values, (rows_x, columns)), (num_dofs, num_pixels)
        )
        """Shape function matrix Nx (num_dofs, nPixels)"""

        self._N_y = sparse.csr_matrix(
            (values, (rows_y, columns)), (num_dofs, num_pixels)
        )
        """Shape function matrix Ny (num_dofs, nPixels)"""

        Op: sparse.csr_matrix = self._N_x @ self._N_x.T + self._N_y @ self._N_y.T

        self.__Op_LU = splu(Op.tocsc())

        tic.tac("DIC", "N_x and N_y", self._verbosity)

        # ----------------------------------------------
        # Build the Laplacian operator (R)
        # ----------------------------------------------
        matrix_type = MatrixType.MASS
        wj_e_q = group_elem.get_weighted_jacobian(matrix_type)  # (ne, nq)
        dN_e_q = group_elem.get_shape_derivatives(matrix_type, 1)  # (ne, nq, dim, npe)

        dNdx = dN_e_q[:, :, 0]
        dNdy = dN_e_q[:, :, 1]

        ind_x = np.arange(0, npe * dim, dim)
        ind_y = ind_x + 1

        dN_x = FeArray.zeros(*dN_e_q.shape[:2], 2, 2 * npe)
        dN_y = FeArray.zeros(*dN_e_q.shape[:2], 2, 2 * npe)

        dN_x[:, :, 0, ind_x] = dNdx
        dN_x[:, :, 1, ind_y] = dNdx
        Bx_e = (wj_e_q * dN_x.T @ dN_x).integrate()  # type: ignore [attr-defined]

        dN_y[:, :, 0, ind_x] = dNdy
        dN_y[:, :, 1, ind_y] = dNdy
        By_e = (wj_e_q * dN_y.T @ dN_y).integrate()  # type: ignore [attr-defined]

        B_e = Bx_e + By_e

        rows = group_elem.get_rows(dim).ravel()
        columns = group_elem.get_columns(dim).ravel()

        self._R = sparse.csr_matrix(
            (B_e.ravel(), (rows, columns)), (num_dofs, num_dofs)
        )
        """Laplacian operator"""

        tic.tac("DIC", "Laplacian operator", self._verbosity)

    def _get_ldic(self, coef: float = 8.0) -> float:
        """Get the characteristic length of the mesh, i.e. coef * the average mesh size."""

        assert coef > 0
        l_dic = coef * float(self.__mesh.get_mesh_size(False).mean())

        return l_dic

    def _get_weights(self) -> _types.FloatArray:
        """Returns the 2D periodic vector field."""

        ldic = self.ldic

        x_n = self.__mesh.coord[:, 0]
        y_n = self.__mesh.coord[:, 1]

        w = np.cos(2 * np.pi * x_n / ldic) * np.sin(2 * np.pi * y_n / ldic)

        w = w.repeat(2)

        return w

    def _compute_l_m(self, img: _types.FloatArray) -> None:
        """Computes DIC matrices."""

        tic = Tic()

        # get image gradient
        grid_gradfy, grid_gradfx = np.gradient(img)
        grad_y = grid_gradfy.ravel()
        grad_x = grid_gradfx.ravel()

        roi = self.roi

        self._L = self._N_x @ sparse.diags(grad_x) + self._N_y @ sparse.diags(grad_y)

        self._M_dic: sparse.csr_matrix = self._L[:, roi] @ self._L[:, roi].T

        # plane wave
        w = self._get_weights()
        # coefs
        w_M = w.T @ self._M_dic @ w
        w_R = w.T @ self._R @ w
        self.__w_M = w_M
        self.__w_R = w_R

        self._M_reg: sparse.csr_matrix = (
            1 / w_M * self._M_dic + self.alpha / w_R * self._R
        )

        # self._M_reg_LU = splu(self._M.tocsc(), permc_spec="MMD_AT_PLUS_A")
        self._M_reg_LU = splu(self._M_reg.tocsc())

        tic.tac("DIC", "Construct L and M", self._verbosity)

    @requires_cv2
    def _get_displacement_from_images(
        self, img1: _types.FloatArray, img2: _types.FloatArray
    ) -> _types.FloatArray:
        """Use open cv to calculate displacements between images."""

        import cv2

        # get the optical flow
        dis = cv2.DISOpticalFlow_create()  # type: ignore
        img1_uint8 = np.uint8(img1 * 2 ** (8 - round(np.log2(img1.max()))))
        img2_uint8 = np.uint8(img2 * 2 ** (8 - round(np.log2(img1.max()))))
        # optical flow
        flow = dis.calc(img1_uint8, img2_uint8, None)

        # Project these displacements onto the pixels
        vx = flow[:, :, 0]
        vy = flow[:, :, 1]
        b = self._N_x @ vx.ravel() + self._N_y @ vy.ravel()

        u0 = self.__Op_LU.solve(b)  # type: ignore

        return u0

    def __check_img_shape(self, img: _types.FloatArray) -> None:
        """Checks whether the image is in the right shape."""

        assert img.shape == self.shape, f"Wrong shape, must be {self.shape}"

    def __get_img_ref(self, img_ref) -> _types.FloatArray:
        """Returns the reference image or checks whether the image entered is the correct shape."""

        if img_ref is None:
            img_ref = self._img_ref
        else:
            assert isinstance(img_ref, np.ndarray), "Must be an numpy array."
            assert img_ref.size == self.roi.size, f"Wrong shape, must be {self.shape}"

        return img_ref

    def solve(
        self,
        img: _types.FloatArray,
        u0: _types.FloatArray | None = None,
        iter_max: int = 1000,
        tol_conv: float = 1e-6,
        img_ref: _types.FloatArray | None = None,
        verbosity=True,
    ) -> _types.FloatArray:
        """Computes the displacement field between the two images.

        Parameters
        ----------
        img : _types.FloatArray
            deformed image (g)
        u0 : _types.FloatArray, optional
            initial displacement field, by default None
            If None, the field is initialized using the `_get_displacement_from_images(img_ref, img)` function if `opencv-python` is installed; otherwise, it is initialized to zeros.
        iter_max : int, optional
            maximum number of iterations, by default 1000
        tol_conv : float, optional
            convergence tolerance (converged once ||b|| <= tol_conv), by default 1e-6
        img_ref : _types.FloatArray, optional
            reference image (f), by default None
        verbosity : bool, optional
            display iterations, by default True

        Returns
        -------
        _types.FloatArray
            computed displacement field (num_dofs)
        """

        self.__check_img_shape(img)
        img_ref = self.__get_img_ref(img_ref)
        diff = img - img_ref
        assert np.linalg.norm(diff) != 0, (
            "img_ref and img are identical; you must provide different images."
        )

        # initial displacement vector
        if u0 is None:
            if CAN_USE_CV2:
                u0 = self._get_displacement_from_images(img_ref, img)
            else:
                u0 = np.zeros(self.__mesh.num_nodes * 2, dtype=float)
        else:
            assert u0.size == self.__mesh.num_nodes * 2, (
                "u0 must be a vector of dimension (2*nn, 1)"
            )
        u = u0.copy()

        # get pixels' coordinates
        grid_x, grid_y = np.meshgrid(
            np.arange(img_ref.shape[1]), np.arange(img_ref.shape[0])
        )
        coord_x, coord_y = grid_x.ravel(), grid_y.ravel()

        from scipy.interpolate import RectBivariateSpline

        img_fct = RectBivariateSpline(
            np.arange(img.shape[0]), np.arange(img.shape[1]), img
        )
        roi = self.roi
        f = img_ref.ravel()[roi]  # reference image as a vector within the roi

        # Assume both images have identical gradients
        R_reg = self.alpha * self._R / self.__w_R
        Lcoef = self._L[:, roi] / self.__w_M

        for iter in range(iter_max):
            ux_p, uy_p = self.compute_pixel_displacement(u)

            g = img_fct.ev((coord_y + uy_p)[roi], (coord_x + ux_p)[roi])
            r = f - g

            b = Lcoef @ r - R_reg @ u
            du = self._M_reg_LU.solve(b)  # type: ignore
            u += du

            norm_b = np.linalg.norm(b)

            if verbosity:
                print(f"Iter {iter + 1:2d} ||b|| {norm_b:.1e}     ", end="\r")

            if norm_b < tol_conv:
                break

        if iter + 1 == iter_max:  # type: ignore
            raise Exception("Image correlation analysis did not converge.")

        return u

    def compute_dic_residual(
        self,
        u: _types.FloatArray,
        img: _types.FloatArray,
        img_ref: _types.FloatArray | None = None,
    ) -> _types.FloatArray:
        """Computes the dic residual between img and img_ref (as a Np x Np matrix).\n
        r_dic = f(x) - g(x + u(x))

        Parameters
        ----------
        u : _types.FloatArray
            finite element displacement field (num_dofs)
        img : _types.FloatArray
            deformed image
        img_ref : _types.FloatArray, optional
            reference image, by default None

        Returns
        -------
        _types.FloatArray
            the dic residual between images (as a Np x Np matrix)
        """

        self.__check_img_shape(img)

        img_ref = self.__get_img_ref(img_ref)

        # Get pixel coordinates
        grid_x, grid_y = np.meshgrid(
            np.arange(img_ref.shape[1]), np.arange(img_ref.shape[0])
        )
        coord_x, coord_y = grid_x.ravel(), grid_y.ravel()

        from scipy.interpolate import RectBivariateSpline

        img_fct = RectBivariateSpline(
            np.arange(img.shape[0]), np.arange(img.shape[1]), img
        )

        f = img_ref.ravel()  # reference image as a vector

        ux_p, uy_p = self.compute_pixel_displacement(u)

        g = img_fct.ev((coord_y + uy_p), (coord_x + ux_p))
        r = f - g

        r_dic = np.reshape(r, self.shape)  # as a matrix

        return r_dic

    def compute_pixel_displacement(
        self, u: _types.FloatArray
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        """Computes pixel displacements based on the finite element displacement field."""

        assert u.size == self.__mesh.num_nodes * 2, (
            f"The displacement vector field has the wrong size. It must be of size {self.__mesh.num_nodes * 2}"
        )

        ux_p = u @ self._N_x
        uy_p = u @ self._N_y

        return ux_p, uy_p

    def save(self, folder: str, filename: str = "dic") -> None:
        """Saves the dic analysis in folder as 'filename.pickle'."""
        path_dic = paths.join(folder, f"{filename}.pickle", mkdir=True)
        with open(path_dic, "wb") as file:
            pickle.dump(self, file)

    def __getstate__(self) -> dict:
        # SuperLU can be neither pickled nor deep-copied, and a mesh copy carries its observers
        return {
            k: None if isinstance(v, SuperLU) else v for k, v in self.__dict__.items()
        }

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        Op: sparse.csr_matrix = self._N_x @ self._N_x.T + self._N_y @ self._N_y.T
        self.__Op_LU = splu(Op.tocsc())
        self._M_reg_LU = splu(self._M_reg.tocsc())

    # tools

    @staticmethod
    def get_circle(
        img: _types.FloatArray, threshold: float, boundary=None, radius_coef=1.0
    ) -> tuple[float, float, float]:
        """Returns the circle properties in the image.

        Parameters
        ----------
        img : _types.FloatArray
            image used
        threshold : float
            threshold for pixel color
        boundary: tuple[tuple[float, float], tuple[float, float]], optional
            ((x_min, x_max),(y_min, y_max)), by default None
        radius_coef : float, optional
            multiplier coef for radius, by default 1.0

        Returns
        -------
        XC, YC, radius
            circle coordinates and radius
        """

        y_color, x_color = np.where(img <= threshold)

        if boundary is None:
            x_min, x_max = 0, img.shape[1]
            y_min, y_max = 0, img.shape[0]
        else:
            assert isinstance(boundary[0], tuple), "Must be a tuple list."
            assert isinstance(boundary[1], tuple), "Must be a tuple list."

            x_min, x_max = boundary[0]
            y_min, y_max = boundary[1]

        mask = np.where(
            (x_color >= x_min)
            & (x_color <= x_max)
            & (y_color >= y_min)
            & (y_color <= y_max)
        )[0]

        coordo_tresh = np.zeros((mask.size, 2), dtype=float)
        coordo_tresh[:, 0] = x_color[mask]
        coordo_tresh[:, 1] = y_color[mask]

        XC = np.mean(coordo_tresh[:, 0]).astype(float)
        YC = np.mean(coordo_tresh[:, 1]).astype(float)

        rays = np.linalg.norm(coordo_tresh - [XC, YC], axis=1)
        radius: float = np.max(rays) * radius_coef

        return XC, YC, radius


# ----------------------------------------------
# DIC Functions
# ----------------------------------------------


def load_dic(folder: str, filename: str = "dic") -> DIC:
    """Loads the dic analysis from the specified folder.

    Parameters
    ----------
    folder : str
        The name of the folder where the dic analysis is saved.
    filename : str, optional
        The dic's file name, by default "dic".

    Returns
    -------
    DIC
        The loaded dic analysis."""

    path_dic = paths.join(folder, f"{filename}.pickle")
    if not paths.exists(path_dic):
        raise Exception(f"The dic analysis does not exist in {path_dic}")

    with open(path_dic, "rb") as file:
        dic: DIC = pickle.load(file)

    return dic
