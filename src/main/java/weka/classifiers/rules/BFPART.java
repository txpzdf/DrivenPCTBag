package weka.classifiers.rules;

import java.util.ArrayList;
import java.util.List;

import weka.classifiers.rules.bfpart.MakeBFDecList;
import weka.classifiers.rules.bfpart.UntreatedDecList;
import weka.classifiers.trees.j48.BinC45ModelSelection;
import weka.classifiers.trees.j48.C45ModelSelection;
import weka.classifiers.trees.j48.ModelSelection;
import weka.core.Instances;
import weka.core.TechnicalInformation;
import weka.core.TechnicalInformation.Field;
import weka.core.TechnicalInformation.Type;
/**
<!-- globalinfo-start -->
 * Class for generating a BFPART (Best-First PART) decision list. Incorporates the Best-First local search algorithm to determine the next node to be considered for analysis (to be split or not) in the construction of each partial C4.5 decision tree. In addition to leaves, also takes into account non-analyzed nodes (neither split, nor leaf) in order to select the branch used to generate the next rule.<br/>
 * <br/>
 * For more information, see:<br/>
 * <br/>
 * Igor Ibarguren and Aritz Lasarguren and Jes&uacute;s M. P&eacute;rez and Javier Muguerza and Olatz Arbelaitz and Ibai Gurrutxaga.  
 * "BFPART: Best-First PART". Information Sciences (2015), submitted.
 * <p/>
<!-- globalinfo-end -->
 *
<!-- technical-bibtex-start -->
 * BibTeX:
 * <pre>
 * &#64;article{Ibarguren2015,
 *    title = "BFPART: Best-First PART",
 *    journal = "Information Sciences (submitted)",
 *    year = "2015",
 *    author = "Igor Ibarguren and Aritz Lasarguren and Jes\'us M. P\'erez and Javier Muguerza and Olatz Arbelaitz and Ibai Gurrutxaga"
 * }
 * </pre>
 * <p/>
<!-- technical-bibtex-end -->
 * *************************************************************************************<br/>
 * Attention! The visibility of the following members of the class 'PART' changed 
 *     to 'protected' instead of 'private' in order to use them here:
 * <ul>
 *   <li>protected MakeDecList m_root;</li>
 *   <li>protected float m_CF = 0.25f;</li>
 *   <li>protected boolean m_useMDLcorrection = true;</li>
 *   <li>protected boolean m_reducedErrorPruning = false;</li>
 *   <li>protected int m_numFolds = 3;</li>
 *   <li>protected boolean m_binarySplits = false;</li>
 *   <li>protected boolean m_unpruned = false;</li>
 *   <li>protected int m_Seed = 1;</li>
 *   <li>protected boolean m_doNotMakeSplitPointActualValue;</li>
 * </ul>
 * Attention! Removed 'final' keywork from the function 'distributionForInstance()' of the
 *     class 'PART' in order to be able to rewrite it here.
 * <ul><li>public double [] distributionForInstance(Instance instance)</li></ul>
 *  
<!-- options-start -->
 * Valid options are: <p/>
 * (Only those ones inherited from PART but not being related to unpruned option, neither reducedErrorPruning option)
 * 
 * <pre> -C &lt;pruning confidence&gt;
 *  Set confidence threshold for pruning.
 *  (default 0.25)</pre>
 * 
 * <pre> -M &lt;minimum number of objects&gt;
 *  Set minimum number of objects per leaf.
 *  (default 2)</pre>
 * 
 * <pre> -B
 *  Use binary splits only.</pre>
 * 
<!-- options-end -->
 *
 * @author Jes&uacute;s M. P&eacute;rez (txus.perez@ehu.eus)
 * @author Igor Ibarguren (igor.ibarguren@ehu.eus) 
 *  <br/>(based on the previous version written in colaboration with Aritz Lasarguren)
 *  <br/>(based on PART.java written by Eibe Frank)
 * @version $Revision: 1.0 $
*/
public class BFPART extends PART{

	/** for serialization */
	private static final long serialVersionUID = -8594414648598333315L;
	
	/** to store untreated leaves */
	public static List<UntreatedDecList> untreatedLeaves = null;
	
	/** to indicate partial tree is built */
	public static boolean isPartialTreeDone;

	
	/**
	 * Returns a string describing classifier
	 * @return a description suitable for
	 * displaying in the explorer/experimenter gui
	 */
	@Override
	public String globalInfo() {

		return  "Class for generating a BFPART (Best-First PART) decision list. "
				+ "Incorporates the Best-First local search algorithm to determine "
				+ "the next node to be considered for analysis (to be split or not) "
				+ "in the construction of each partial C4.5 decision tree."
				+ "When building partial trees, homogeneous nodes are not treated until the end."
				+ "Partial trees are pruned before extracting a rule."
				+ "In addition to leaves, also takes into account non-analyzed nodes "
				+ "(neither split, nor leaf) in order to select the branch used to "
				+ "generate the next rule. "
				+ "For more information, see:\n\n"
				+ getTechnicalInformation().toString();
	}

	/**
	 * Returns an instance of a TechnicalInformation object, containing 
	 * detailed information about the technical background of this class,
	 * e.g., paper reference or book this class is based on.
	 * 
	 * @return the technical information about this class
	 */
	@Override
	public TechnicalInformation getTechnicalInformation() {
		TechnicalInformation 	result;

		result = new TechnicalInformation(Type.ARTICLE);
		result.setValue(Field.AUTHOR, "Igor Ibarguren and Aritz Lasarguren and Jesús M. Pérez and Javier Muguerza and Olatz Arbelaitz and Ibai Gurrutxaga");
		result.setValue(Field.YEAR, "2015");
		result.setValue(Field.TITLE, "BFPART: Best-First PART");
		result.setValue(Field.JOURNAL, "Information Sciences (submitted)");

		return result;
	}

	/**
	 * Generates the classifier.
	 * (Implements the BFPART algorithm tested in the paper from getTechnicalInformation(),
	 *  so it does not implement the options binarySplits, unpruned and reducedErrorPruning of PART)
	 *
	 * @param instances the data to train with
	 * @throws Exception if classifier can't be built successfully
	 */
	@Override
	public void buildClassifier(Instances instances) 
			throws Exception {

		// can classifier handle the data?
		getCapabilities().testWithFail(instances);

		// remove instances with missing class
		instances = new Instances(instances);
		instances.deleteWithMissingClass();

		ModelSelection modSelection;

		if(m_reducedErrorPruning){
			// TODO Implement the option reducedErrorPruning of PART
			throw new Exception("This option is still unimplemented. Please select the False option for the reducedErrorPruning parameter");
		}
		
		if(m_unpruned){
			// TODO Implement the option unpruned of PART
			throw new Exception("This option is still unimplemented. Please select the False option for the unpruned parameter");
		}
		
		if (m_binarySplits){
			modSelection = new BinC45ModelSelection(getMinNumObj(), instances,
			        m_useMDLcorrection, m_doNotMakeSplitPointActualValue);
		}
		else
			modSelection = new C45ModelSelection(getMinNumObj(), instances,
			        m_useMDLcorrection, m_doNotMakeSplitPointActualValue);
		

		m_root = new MakeBFDecList(modSelection, m_CF, getMinNumObj());
		untreatedLeaves = new ArrayList<UntreatedDecList>();

		((MakeBFDecList)m_root).buildClassifier(instances);

		if (getBinarySplits()) {
			((BinC45ModelSelection)modSelection).cleanup();
		} else {
			((C45ModelSelection)modSelection).cleanup();
		}
	}

	/**
	 * Returns a description of the classifier
	 * 
	 * @return a string representation of the classifier
	 */
	@Override
	public String toString() {

		if (m_root == null) {
			return "No classifier built";
		}
		return "BFPART decision list\n------------------\n\n" + m_root.toString();
	}

	public static void main(String[] args){
		runClassifier(new BFPART(), args);
	}
}
