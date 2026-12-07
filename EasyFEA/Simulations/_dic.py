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

    Measures a displacement field by correlating a deformed image against a reference image over a finite-element mesh, minimising the gray-level residual (global/FE-DIC). It reuses the same mesh and Gauss-point integration machinery as the forward simulations, but solves a correlation problem rather than a mechanical one.
    """

    def __init__(
        self,
        mesh: Mesh,
        imgRef: _types.FloatArray,
        lr: float = 0.0,
        verbosity: bool = False,
    ):
        """Creates a DIC analysis.

        Parameters
        ----------
        mesh : Mesh
            pixel-based mesh used for dic.
        imgRef : _types.FloatArray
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
        self._imgRef = imgRef
        # Updating self._imgRef will automatically update the roi and

        # regul
        self._lr = lr
        # Updating self._lr will automatically update the matrices
        # That's why we can comment on the following line
        # self.Compute_L_M(imgRef)

    # mesh properties

    @property
    def mesh(self) -> Mesh:
        """pixel-based mesh used for dic."""
        return self.__mesh

    @property
    def ldic(self) -> float:
        """8 * mean(meshSize) (see Get_ldic())"""
        return self._Get_ldic()

    def Get_scaled_mesh(self, scale: float = 1.0) -> Mesh:
        assert scale != 0.0
        meshC = self.__mesh.copy()
        [meshC._remove_observer(observer) for observer in meshC.observers.copy()]
        meshC.coord = meshC.coord * scale
        return meshC

    # image properties

    @property
    def _imgRef(self) -> _types.FloatArray:
        """reference image (f)

        WARNING
        -------
        Updating _imgRef will automatically update the roi, initialize the shape functions and construct the laplacian operator!
        """
        return self.__imgRef.copy()

    @_imgRef.setter
    def _imgRef(self, img: np.ndarray):
        # images
        assert isinstance(img, np.ndarray), "Must be a numpy array."
        self.__imgRef = img

        # initialize ROI and shape functions and shape function derivatives
        self.__init__roi()
        self.__init__Phi_opLap()

    @property
    def shape(self) -> tuple[int, int]:
        """reference image shape"""
        return self._imgRef.shape  # type: ignore [return-value]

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
        Changing this parameter will automatically update the matrices with the _Compute_L_M() function!
        """
        assert value >= 0.0, "lr must be >= 0.0"
        self.__lr = value
        self._Compute_L_M(self._imgRef)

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
    def _Get_coords(img: np.ndarray) -> _types.IntArray:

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

        imgRef = self._imgRef
        mesh = self.__mesh

        # get pixels' coordinates
        coordPixel = self._Get_coords(imgRef)

        # pixels used in elements, each in a single element, with their coordinates
        # an element holds its pixels on [min, max) along each axis
        groupElem = mesh.group_elem
        max_e = np.ceil(mesh.coord[groupElem.connect].max(1))  # (Ne, 3)
        element_n, coordPixelInElem = groupElem._get_containing_elements(
            coordPixel,
            keep=lambda pixels_p, elements_p: (
                coordPixel[pixels_p, :2] < max_e[elements_p, :2]
            ).all(1),
        )  # (Npixel,), (Npixel, 2)

        # group the pixels by element
        pixels = np.flatnonzero(element_n >= 0)
        order = pixels[np.argsort(element_n[pixels], kind="stable")]
        start_e = np.searchsorted(element_n[order], np.arange(mesh.num_elements + 1))
        connectPixel = np.empty(mesh.num_elements, dtype=object)  # (Ne, ?)
        for e in range(mesh.num_elements):
            connectPixel[e] = order[start_e[e] : start_e[e + 1]]

        self.__connectPixel = connectPixel
        """connectivity matrix linking the pixels used for each element."""
        self.__coordPixelInElem: _types.FloatArray = coordPixelInElem  # type: ignore
        """pixel coordinates in the reference element (xi, eta)."""

        # create roi (as a vector)
        roi = np.zeros(coordPixel.shape[0], dtype=int)
        roi[pixels] = 1
        self.__roi = np.asarray(roi == 1, dtype=bool)

        tic.tac("DIC", "ROI", self._verbosity)

    @property
    def roi(self) -> _types.IntArray:
        """roi as a vector."""
        return self.__roi.copy()

    @property
    def ROI(self) -> _types.IntArray:
        """roi as a matrix."""
        return self.roi.reshape(self.shape)

    def __init__Phi_opLap(self) -> None:
        """Initializes shape functions and the Laplacian operator."""

        mesh = self.__mesh
        groupElem = mesh.group_elem
        Ne = groupElem.num_elements
        nPe = groupElem.num_nodes_per_element

        connectPixel = self.__connectPixel
        coordInElem = self.__coordPixelInElem
        Ntild = groupElem._shape_functions()

        # ----------------------------------------------
        # Build the shape function matrix for pixels (N)
        # ----------------------------------------------
        list_rowsX: list[_types.IntArray] = []
        list_columns: list[_types.IntArray] = []
        list_values: list[_types.FloatArray] = []

        # Evaluate shape functions for each pixels' coordinates
        x_p, y_p = coordInElem[:, 0], coordInElem[:, 1]
        phi_n_pixels = np.array(
            [np.reshape([Ntild[n, 0](x_p, y_p)], -1) for n in range(nPe)]
        )

        tic = Tic()

        # Possible without the loop?
        # No, it is not possible without the loop because connectPixel doesn't have the same number of columns in each row.
        # In addition, if you remove it, you'll have to make several list comprehension.
        for e in range(Ne):
            # Get the nodes and pixels used by the element
            nodes = groupElem.connect[e]
            pixels = np.asarray(connectPixel[e], dtype=int)
            # Retrieve evaluated functions
            phi = phi_n_pixels[:, pixels]

            # line construction
            rowsX = (
                BoundaryCondition.get_dofs_nodes(["x", "y"], nodes, ["x"])
                .reshape(-1, 1)
                .repeat(pixels.size)
            )
            # get columns in which for placing values
            columns = pixels.reshape(1, -1).repeat(nPe, 0).ravel()

            list_rowsX.append(rowsX)
            list_columns.append(columns)
            list_values.append(phi.ravel())

        # concatenate values
        rowsX = np.concatenate(list_rowsX, dtype=int)
        rowsY = rowsX + 1
        columns = np.concatenate(list_columns, dtype=int)
        values = np.concatenate(list_values, dtype=float)

        dim = 2
        Ndof = groupElem.num_nodes * dim
        Npixels = coordInElem.shape[0]

        self._N_x = sparse.csr_matrix((values, (rowsX, columns)), (Ndof, Npixels))
        """Shape function matrix Nx (Ndof, nPixels)"""

        self._N_y = sparse.csr_matrix((values, (rowsY, columns)), (Ndof, Npixels))
        """Shape function matrix Ny (Ndof, nPixels)"""

        Op: sparse.csr_matrix = self._N_x @ self._N_x.T + self._N_y @ self._N_y.T

        self.__Op_LU = splu(Op.tocsc())

        tic.tac("DIC", "N_x and N_y", self._verbosity)

        # ----------------------------------------------
        # Build the Laplacian operator (R)
        # ----------------------------------------------
        matrixType = MatrixType.mass
        wJ_e_pg = groupElem.get_weighted_jacobian(matrixType)  # (Ne, nPg)
        dN_e_pg = groupElem.get_shape_derivatives(matrixType, 1)  # (Ne, nPg, dim, nPe)

        dNdx = dN_e_pg[:, :, 0]
        dNdy = dN_e_pg[:, :, 1]

        ind_x = np.arange(0, nPe * dim, dim)
        ind_y = ind_x + 1

        dN_x = FeArray.zeros(*dN_e_pg.shape[:2], 2, 2 * nPe)
        dN_y = FeArray.zeros(*dN_e_pg.shape[:2], 2, 2 * nPe)

        dN_x[:, :, 0, ind_x] = dNdx
        dN_x[:, :, 1, ind_y] = dNdx
        Bx_e = (wJ_e_pg * dN_x.T @ dN_x).integrate()  # type: ignore [attr-defined]

        dN_y[:, :, 0, ind_x] = dNdy
        dN_y[:, :, 1, ind_y] = dNdy
        By_e = (wJ_e_pg * dN_y.T @ dN_y).integrate()  # type: ignore [attr-defined]

        B_e = Bx_e + By_e

        rows = groupElem.get_rows(dim).ravel()
        columns = groupElem.get_columns(dim).ravel()

        self._R = sparse.csr_matrix((B_e.ravel(), (rows, columns)), (Ndof, Ndof))
        """Laplacian operator"""

        tic.tac("DIC", "Laplacian operator", self._verbosity)

    def _Get_ldic(self, coef: float = 8.0) -> float:
        """Get the characteristic length of the mesh, i.e. coef * the average mesh size."""

        assert coef > 0
        l_dic = coef * float(self.__mesh.get_mesh_size(False).mean())

        return l_dic

    def _Get_w(self) -> _types.FloatArray:
        """Returns the 2D periodic vector field."""

        ldic = self.ldic

        x_n = self.__mesh.coord[:, 0]
        y_n = self.__mesh.coord[:, 1]

        w = np.cos(2 * np.pi * x_n / ldic) * np.sin(2 * np.pi * y_n / ldic)

        w = w.repeat(2)

        return w

    def _Compute_L_M(self, img: _types.FloatArray) -> None:
        """Computes DIC matrices."""

        tic = Tic()

        # get image gradient
        grid_Gradfy, grid_Gradfx = np.gradient(img)
        gradY = grid_Gradfy.ravel()
        gradX = grid_Gradfx.ravel()

        roi = self.roi

        self._L = self._N_x @ sparse.diags(gradX) + self._N_y @ sparse.diags(gradY)

        self._M_dic: sparse.csr_matrix = self._L[:, roi] @ self._L[:, roi].T

        # plane wave
        w = self._Get_w()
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
    def _Get_u_from_images(
        self, img1: _types.FloatArray, img2: _types.FloatArray
    ) -> _types.FloatArray:
        """Use open cv to calculate displacements between images."""

        import cv2

        # get the optical flow
        DIS = cv2.DISOpticalFlow_create()  # type: ignore
        IMG1_uint8 = np.uint8(img1 * 2 ** (8 - round(np.log2(img1.max()))))
        IMG2_uint8 = np.uint8(img2 * 2 ** (8 - round(np.log2(img1.max()))))
        # optical flow
        Flow = DIS.calc(IMG1_uint8, IMG2_uint8, None)

        # Project these displacements onto the pixels
        vx = Flow[:, :, 0]
        vy = Flow[:, :, 1]
        b = self._N_x @ vx.ravel() + self._N_y @ vy.ravel()

        u0 = self.__Op_LU.solve(b)  # type: ignore

        return u0

    def __Test_img(self, img: _types.FloatArray) -> None:
        """Checks whether the image is in the right shape."""

        assert img.shape == self.shape, f"Wrong shape, must be {self.shape}"

    def __Get_imgRef(self, imgRef) -> _types.FloatArray:
        """Returns the reference image or checks whether the image entered is the correct shape."""

        if imgRef is None:
            imgRef = self._imgRef
        else:
            assert isinstance(imgRef, np.ndarray), "Must be an numpy array."
            assert imgRef.size == self.roi.size, f"Wrong shape, must be {self.shape}"

        return imgRef

    def Solve(
        self,
        img: _types.FloatArray,
        u0: _types.FloatArray | None = None,
        iterMax: int = 1000,
        tolConv: float = 1e-6,
        imgRef: _types.FloatArray | None = None,
        verbosity=True,
    ) -> _types.FloatArray:
        """Computes the displacement field between the two images.

        Parameters
        ----------
        img : _types.FloatArray
            deformed image (g)
        u0 : _types.FloatArray, optional
            initial displacement field, by default None
            If None, the field is initialized using the `_Get_u_from_images(imgRef, img)` function if `opencv-python` is installed; otherwise, it is initialized to zeros.
        iterMax : int, optional
            maximum number of iterations, by default 1000
        tolConv : float, optional
            convergence tolerance (converged once ||b|| <= tolConv), by default 1e-6
        imgRef : _types.FloatArray, optional
            reference image (f), by default None
        verbosity : bool, optional
            display iterations, by default True

        Returns
        -------
        _types.FloatArray
            computed displacement field (Ndof)
        """

        self.__Test_img(img)
        imgRef = self.__Get_imgRef(imgRef)
        diff = img - imgRef
        assert np.linalg.norm(diff) != 0, (
            "imgRef and img are identical; you must provide different images."
        )

        # initial displacement vector
        if u0 is None:
            if CAN_USE_CV2:
                u0 = self._Get_u_from_images(imgRef, img)
            else:
                u0 = np.zeros(self.__mesh.num_nodes * 2, dtype=float)
        else:
            assert u0.size == self.__mesh.num_nodes * 2, (
                "u0 must be a vector of dimension (2*Nn, 1)"
            )
        u = u0.copy()

        # get pixels' coordinates
        gridX, gridY = np.meshgrid(
            np.arange(imgRef.shape[1]), np.arange(imgRef.shape[0])
        )
        coordX, coordY = gridX.ravel(), gridY.ravel()

        from scipy.interpolate import RectBivariateSpline

        img_fct = RectBivariateSpline(
            np.arange(img.shape[0]), np.arange(img.shape[1]), img
        )
        roi = self.roi
        f = imgRef.ravel()[roi]  # reference image as a vector within the roi

        # Assume both images have identical gradients
        R_reg = self.alpha * self._R / self.__w_R
        Lcoef = self._L[:, roi] / self.__w_M

        for iter in range(iterMax):
            ux_p, uy_p = self.Calc_pixelDisplacement(u)

            g = img_fct.ev((coordY + uy_p)[roi], (coordX + ux_p)[roi])
            r = f - g

            b = Lcoef @ r - R_reg @ u
            du = self._M_reg_LU.solve(b)  # type: ignore
            u += du

            norm_b = np.linalg.norm(b)

            if verbosity:
                print(f"Iter {iter + 1:2d} ||b|| {norm_b:.1e}     ", end="\r")

            if norm_b < tolConv:
                break

        if iter + 1 == iterMax:  # type: ignore
            raise Exception("Image correlation analysis did not converge.")

        return u

    def Calc_r_dic(
        self,
        u: _types.FloatArray,
        img: _types.FloatArray,
        imgRef: _types.FloatArray | None = None,
    ) -> _types.FloatArray:
        """Computes the dic residual between img and imgRef (as a Np x Np matrix).\n
        r_dic = f(x) - g(x + u(x))

        Parameters
        ----------
        u : _types.FloatArray
            finite element displacement field (Ndof)
        img : _types.FloatArray
            deformed image
        imgRef : _types.FloatArray, optional
            reference image, by default None

        Returns
        -------
        _types.FloatArray
            the dic residual between images (as a Np x Np matrix)
        """

        self.__Test_img(img)

        imgRef = self.__Get_imgRef(imgRef)

        # Get pixel coordinates
        gridX, gridY = np.meshgrid(
            np.arange(imgRef.shape[1]), np.arange(imgRef.shape[0])
        )
        coordX, coordY = gridX.ravel(), gridY.ravel()

        from scipy.interpolate import RectBivariateSpline

        img_fct = RectBivariateSpline(
            np.arange(img.shape[0]), np.arange(img.shape[1]), img
        )

        f = imgRef.ravel()  # reference image as a vector

        ux_p, uy_p = self.Calc_pixelDisplacement(u)

        g = img_fct.ev((coordY + uy_p), (coordX + ux_p))
        r = f - g

        r_dic = np.reshape(r, self.shape)  # as a matrix

        return r_dic

    def Calc_pixelDisplacement(
        self, u: _types.FloatArray
    ) -> tuple[_types.FloatArray, _types.FloatArray]:
        """Computes pixel displacements based on the finite element displacement field."""

        assert u.size == self.__mesh.num_nodes * 2, (
            f"The displacement vector field has the wrong size. It must be of size {self.__mesh.num_nodes * 2}"
        )

        ux_p = u @ self._N_x
        uy_p = u @ self._N_y

        return ux_p, uy_p

    def Save(self, folder: str, filename: str = "dic") -> None:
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
    def Get_Circle(
        img: _types.FloatArray, threshold: float, boundary=None, radiusCoef=1.0
    ) -> tuple[float, float, float]:
        """Returns the circle properties in the image.

        Parameters
        ----------
        img : _types.FloatArray
            image used
        threshold : float
            threshold for pixel color
        boundary: tuple[tuple[float, float], tuple[float, float]], optional
            ((xMin, xMax),(yMin, yMax)), by default None
        radiusCoef : float, optional
            multiplier coef for radius, by default 1.0

        Returns
        -------
        XC, YC, radius
            circle coordinates and radius
        """

        yColor, xColor = np.where(img <= threshold)

        if boundary is None:
            xMin, xMax = 0, img.shape[1]
            yMin, yMax = 0, img.shape[0]
        else:
            assert isinstance(boundary[0], tuple), "Must be a tuple list."
            assert isinstance(boundary[1], tuple), "Must be a tuple list."

            xMin, xMax = boundary[0]
            yMin, yMax = boundary[1]

        mask = np.where(
            (xColor >= xMin) & (xColor <= xMax) & (yColor >= yMin) & (yColor <= yMax)
        )[0]

        coordoTresh = np.zeros((mask.size, 2), dtype=float)
        coordoTresh[:, 0] = xColor[mask]
        coordoTresh[:, 1] = yColor[mask]

        XC = np.mean(coordoTresh[:, 0]).astype(float)
        YC = np.mean(coordoTresh[:, 1]).astype(float)

        rays = np.linalg.norm(coordoTresh - [XC, YC], axis=1)
        radius: float = np.max(rays) * radiusCoef

        return XC, YC, radius


# ----------------------------------------------
# DIC Functions
# ----------------------------------------------


def Load_DIC(folder: str, filename: str = "dic") -> DIC:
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
