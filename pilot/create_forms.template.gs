/**
 * WikiFlow pilot: creates one Google Form per rater (eight in total) and one
 * spreadsheet that collects every form's responses (one tab per form) plus a
 * "Form links" tab listing the URLs to send.
 *
 * Usage: open https://script.google.com, New project, paste this file, choose
 * createAllForms, click Run and grant access. Run it only once; each run creates
 * a new set of forms.
 *
 * The forms never reveal which list an article came from. The key is in
 * survey_key.csv (written next to this script by pilot/make_survey_groups.py)
 * and must not be shared with raters.
 */
const SURVEYS = __SURVEYS__;

const AS_OF = 'September 1, 2026';

const INTRO =
  'Thank you for helping evaluate WikiFlow, a tool that suggests Wikipedia articles in the scope of ' +
  'WikiProject Artificial Intelligence for volunteers to check.\n\n' +
  'Each of the following pages shows one article. Its link opens a frozen copy of the article as it ' +
  'stood on August 31, 2026. Please read it and judge it as of ' + AS_OF + '.\n\n' +
  'Rules:\n' +
  '• Use only the frozen link. Do not open the current version, the page history or the talk page.\n' +
  '• Answer as if it were ' + AS_OF + '. If you know about later news, please do not use it.\n' +
  '• The articles come in a random order; there are no right answers.\n\n' +
  'Each article has two questions. Expect about 5 minutes per article. No personal data is collected.';

function createAllForms() {
  const sheet = SpreadsheetApp.create('WikiFlow pilot responses (September 2026)');
  const links = sheet.getSheets()[0].setName('Form links');
  links.appendRow(['Survey', 'Articles', 'Form link (send this)', 'Edit link (team only)']);

  SURVEYS.forEach(function (survey) {
    const form = FormApp.create('WikiFlow article review — ' + survey.survey);
    form.setDescription(INTRO)
      .setCollectEmail(false)
      .setProgressBar(true)
      .setShowLinkToRespondAgain(false)
      .setConfirmationMessage('Thank you! Your answers have been recorded.');

    survey.articles.forEach(function (article, index) {
      const number = index + 1;
      const label = 'Article ' + number + ' of ' + survey.articles.length + ': ' + article.title;
      form.addPageBreakItem()
        .setTitle(label)
        .setHelpText('Open the frozen version (as of August 31, 2026):\n' + article.link);

      form.addMultipleChoiceItem()
        .setTitle('[' + number + '] As of ' + AS_OF + ', does this article need updating?')
        .setHelpText('Consider whether it is outdated, missing important recent developments, inaccurate or poorly sourced.')
        .setChoiceValues([
          'Yes — substantial update needed',
          'Yes — minor update needed',
          'No — it is up to date',
          "Can't tell"
        ])
        .setRequired(true);

      form.addScaleItem()
        .setTitle('[' + number + '] How interested are you in this article?')
        .setBounds(1, 5)
        .setLabels('Not at all', 'Very interested')
        .setRequired(true);
    });

    form.setDestination(FormApp.DestinationType.SPREADSHEET, sheet.getId());
    links.appendRow([survey.survey, survey.articles.length, form.getPublishedUrl(), form.getEditUrl()]);
  });

  links.autoResizeColumns(1, 4);
  Logger.log('Responses and form links: ' + sheet.getUrl());
}
